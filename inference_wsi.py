#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Aug 20 16:08:23 2025

@author: chenz17
"""

import os
import json
from tqdm import tqdm

import numpy as np
#from skimage.io import imread
#from skimage.exposure import is_low_contrast
from PIL import Image
from scipy.stats import skew
import pandas as pd

import openslide
from openslide.deepzoom import DeepZoomGenerator

import torch
from torchvision import transforms as T
print('PyTorch version: {}'.format(torch.__version__))
if torch.cuda.is_available():
    print("GPU available: {}".format(torch.cuda.get_device_name()))
    device = torch.device('cuda:0')
else:
    print("GPU unavailable")
    device = torch.device('cpu')

import cv2


def initialize_stain_normalizer(target_img=None):
    from model_components.torch_macenko import Macenko_Normalizer
    stain_normalizer = Macenko_Normalizer()
    if not target_img:
        target_img = '/data/MIP/harmon-lab/mpca/tiles/tmas_20x_250/TMA97A-8-2/TMA97A-8-2_3625-3625_ws-0.06_tumor-0.86_neopla-9_inflam-4_.png'
    target_img = Image.open('/data/MIP/harmon-lab/mpca/tiles/tmas_20x_250/TMA97A-8-2/TMA97A-8-2_3625-3625_ws-0.06_tumor-0.86_neopla-9_inflam-4_.png').convert('RGB')
    target_img = T.ToTensor()(target_img)
    C,H,W = target_img.shape
    target_img = torch.reshape(target_img,(1,C,H,W))
    target_img = target_img.to(device)
    stain_normalizer.fit(target_img)
    print('Stain normalizer initialized and fitted')
    return stain_normalizer

def extract_cancer_regions(wsi, cancer_json_path):
    try:
        with open(os.path.join(cancer_json_path,wsi+'_cancer.json')) as f:
            cancer = json.load(f)
        cancer_regions = [np.array(item['geometry']['coordinates']).astype('int32').transpose(1,0,2) for item in cancer]
    except:
        cancer_regions = None
    return cancer_regions


def process_wsi(model, wsi, extension, wsi_path, tile_size, magnification, stain_normalizer,
                save_path,
                pixel_overlap=0, limit_bounds=True, cancer_regions=None,
                ws_threshold=0.45, laplacian_threshold=85.0):
    try:
        slide = openslide.OpenSlide(os.path.join(wsi_path,wsi+'.'+extension))
    except:
        print('{} not found!'.format(wsi))
        return
    acq_mag = 10.0/float(slide.properties[openslide.PROPERTY_NAME_MPP_X])
    base_mag = int(20*round(float(acq_mag)/20))
    physSize = round(tile_size*acq_mag/base_mag)
    tiles = DeepZoomGenerator(slide,tile_size=physSize-round(pixel_overlap*acq_mag/base_mag), 
                              overlap=round(pixel_overlap*acq_mag/base_mag/2), 
                              limit_bounds=limit_bounds)
    tile_lvls = tuple(base_mag/(tiles._l_z_downsamples[i]*tiles._l0_l_downsamples[tiles._slide_from_dz_level[i]]) for i in range(0,tiles.level_count))
    if magnification not in tile_lvls:
        print('Magnification {}x not found in {}'.format(magnification, wsi))
        return
    lvl = tile_lvls.index(magnification)
    x_tiles,y_tiles = tiles.level_tiles[lvl]
    
    # Create a list for tiles of interest
    xy_list = []
    coords_list = []
    if not cancer_regions:
        print('No cancer detection provided for {}'.format(wsi))
        for y in range(y_tiles):
            for x in range(x_tiles):
                xy_list.append((x,y))
                coords_list.append(tiles.get_tile_coordinates(lvl,(x,y))[0])
    else:
        for y in range(y_tiles):
            for x in range(x_tiles):
                cancer_tile = False
                tile_coords = tiles.get_tile_coordinates(lvl,(x,y))[0]
                coord_x = tile_coords[0]
                coord_y = tile_coords[1]
                bbox = ((coord_x,coord_y),(coord_x,coord_y+tile_size),
                        (coord_x+tile_size,coord_y+tile_size),(coord_x+tile_size,coord_y))
                for obj in cancer_regions:
                    dist0 = cv2.pointPolygonTest(obj, bbox[0], True)
                    dist1 = cv2.pointPolygonTest(obj, bbox[1], True)
                    dist2 = cv2.pointPolygonTest(obj, bbox[2], True)
                    dist3 = cv2.pointPolygonTest(obj, bbox[3], True)
                    if np.max([dist1,dist2,dist3,dist0])>=0:
                        cancer_tile = True
                        break
                if cancer_tile:
                    xy_list.append((x,y))
                    coords_list.append(tile_coords)
    coords_list = np.array(coords_list)
    print('Total number of cancer tiles for {} is {}'.format(wsi, len(xy_list)))
    if len(xy_list)==0:
        return
    
    # Pull tiles and run inference
    mean = (0.623,0.459,0.582)
    std = (0.214,0.227,0.190)
    transform = T.Compose([T.Resize(size=(256,256)),T.ToTensor()])
    img_normalizer = T.Normalize(mean=mean, std=std)
    model.eval()
    #wq,wk,wv = torch.split(model.attn_clf.attn.in_proj_weight,[2048,2048,2048],dim=0)
    with torch.no_grad():
        wsi_features_p = torch.zeros((len(xy_list),1600),device=device)
        selected_id = []
        for ii,xy in enumerate(xy_list):
            tile_pull = tiles.get_tile(lvl,xy).convert('RGB')
            bw_array = np.array(tile_pull.convert('L'))
            bw = bw_array/255
            prop_ws = (bw > 0.75).sum()/(bw>0).sum()
            laplacian_var = cv2.Laplacian(bw_array, cv2.CV_64F).var()
            if prop_ws<=ws_threshold and laplacian_var>=laplacian_threshold:
                selected_id.append(ii)
                tile_tensor = img_normalizer(stain_normalizer.transform(transform(tile_pull).unsqueeze(0).to(device)))
                tile_feature = model.extract_feature(tile_tensor)
                wsi_features_p[ii:ii+1,:] = tile_feature.detach().clone()
        if len(selected_id)>0:        
            wsi_features = wsi_features_p[selected_id]
            coords_array = coords_list[selected_id]
            wsi_pred,wsi_attn_prob = model.inference_on_features(wsi_features,output_prob=True)
            # run inference on individual tile feature
            tile_pred = torch.zeros((len(wsi_features),2),device=device)
            for jj in range(len(wsi_features)):
                tile_pred[jj] = model.inference_on_features(wsi_features[jj:jj+1])
            np.save(os.path.join(save_path, wsi+'_tile_pred.npy'), tile_pred.cpu().numpy())
            np.save(os.path.join(save_path, wsi+'_coords.npy'), coords_array)
            np.save(os.path.join(save_path, wsi+'_slide_pred.npy'), wsi_pred.cpu().numpy())
            np.save(os.path.join(save_path, wsi+'_probs.npy'),wsi_attn_prob.cpu().numpy())
            print('{} processing completed'.format(wsi))
        else:
            print('{} has no tiles of interest'.format(wsi))

def process_raw(wsi, files_path):
    try:
        coords = np.load(os.path.join(files_path,wsi+'_coords.npy'))
        tile_pred = np.load(os.path.join(files_path,wsi+'_tile_pred.npy'))
        probs = np.load(os.path.join(files_path,wsi+'_probs.npy'))
        slide_pred = np.load(os.path.join(files_path,wsi+'_slide_pred.npy'))
    except:
        print('No output files found for {}'.format(wsi))
        return {'wsi':wsi}
    num_tiles = tile_pred.shape[0]
    ar_pos = np.sum(tile_pred[:,0]>0)
    ar_neg = np.sum(tile_pred[:,0]<0)
    ne_pos = np.sum(tile_pred[:,1]>0)
    ne_neg = np.sum(tile_pred[:,1]<0)
    double_pos = np.sum(np.min(tile_pred,axis=1)>0)

    model_prediction = 1/(np.exp(-slide_pred) + 1)
    avg_tile_logits = 1/(np.exp(-tile_pred.mean(axis=0))+1)
    tile_pred_prob = 1/(np.exp(-tile_pred)+1)
    avg_tile_prob_model = np.diag(probs@tile_pred_prob)
    
    avg_tile_prob = tile_pred_prob.mean(axis=0)
    
    ratio_of_pos = (ar_pos/num_tiles,ne_pos/num_tiles)
    
    ar_pos_logit = tile_pred[tile_pred[:,0]>0,0]
    ne_pos_logit = tile_pred[tile_pred[:,1]>0,1]
    ar_pos_prob = 1/(np.exp(-ar_pos_logit)+1)
    ne_pos_prob = 1/(np.exp(-ne_pos_logit)+1)
    skewnesses_tuple = (skew(ar_pos_prob),skew(ne_pos_prob))
    return {'wsi':wsi, 'num_tiles':num_tiles, 'ar_pos':ar_pos, 'ar_neg':ar_neg, 'ne_pos':ne_pos, 'ne_neg':ne_neg,
            'double_pos':double_pos, 'AR score':model_prediction[0], 'NE score':model_prediction[1],
            'avg tile logits AR':avg_tile_logits[0], 'avg tile logits NE':avg_tile_logits[1],
            'avg tile probs (attn weights) AR':avg_tile_prob_model[0], 'avg tile probs (attn weights) NE':avg_tile_prob_model[1],
            'avg tile probs AR':avg_tile_prob[0], 'avg tile probs NE':avg_tile_prob[1],
            'ratio AR':ratio_of_pos[0], 'ratio NE':ratio_of_pos[1],
            'skewness AR':skewnesses_tuple[0], 'skewness NE':skewnesses_tuple[1]}
            
if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Run inference on WSI")
    
    parser.add_argument("--model-weights", type=str, default='trained_weights/NEURAL_PCA.pth')
    parser.add_argument("--dictionary", type=str, default="trained_weights/dictionary.pt")
    parser.add_argument("--wsi-list",type=str,default="")
    parser.add_argument("--wsi-path",type=str,default="")
    parser.add_argument("--wsi-extension",type=str,default="tif")
    parser.add_argument("--magnification",type=int,default=40)
    parser.add_argument("--tile-size",type=int,default=250)
    parser.add_argument("--save-path",type=str,default="")
    parser.add_argument("--ws-threshold",type=float,default=0.45)
    parser.add_argument("--laplacian-threshold",type=float,default=85.0)
    parser.add_argument("--cancer-detection",type=str,default="",
                        help="Path to cancer detection json")
    
    # Unlikely to change
    parser.add_argument("--pixel-overlap",type=int,default=0)
    parser.add_argument("--limit-bounds",action="store_false")

    
    
    args = parser.parse_args()
    
    #Initialize neural_pca and stain_normalizer
    from model_components.CAE_components import Encoder,Feature_Projector,Attention_Module,NEURAL_PCA
    encoder = Encoder()
    m_projector = Feature_Projector(in_features=16*16*16,n_atoms=1600)
    hc_projector = Feature_Projector(in_features=16*16*16,n_atoms=300)
    dictionary = torch.load(args.dictionary, map_location=torch.device('cpu'))
    attn_clf = Attention_Module(in_features=1600,embed_dim=2048,num_heads=1)
    neural_pca = NEURAL_PCA(encoder=encoder, m_projector=m_projector, hc_projector=hc_projector,
                            attn_clf=attn_clf, dictionary=dictionary)
    checkpoint = torch.load(args.model_weights)
    neural_pca.load_state_dict(checkpoint['model_state_dict'])
    neural_pca = neural_pca.to(device)
    neural_pca.eval()
    
    stain_normalizer = initialize_stain_normalizer()
    
    
    # WSI list
    try:
        with open(args.wsi_list,'r') as f:
            wsi_list = json.load(f)
    except:
        print('No WSI list json file provided.')
    
    assert os.path.isdir(args.wsi_path)
    assert args.wsi_extension in ['svs','tif','tiff']
    
    
    # Processing WSI
    recording = {'wsi':[], 'num_tiles':[], 'ne_pos':[], 'ne_neg':[],
                 'NE score':[], 'avg tile logits NE':[],
                 'avg tile probs (attn weights) NE':[], 'avg tile probs NE':[],
                 'ratio NE':[], 'skewness NE':[]}
    for wsi in wsi_list:
        cancer_regions = extract_cancer_regions(wsi=wsi,cancer_json_path=args.cancer_detection)
        process_wsi(model=neural_pca, wsi=wsi, extension=args.wsi_extension, 
                    wsi_path=args.wsi_path, tile_size=args.tile_size, 
                    magnification=args.magnification, stain_normalizer=stain_normalizer,
                    save_path=args.save_path,
                    pixel_overlap=args.pixel_overlap, limit_bounds=args.limit_bounds, 
                    cancer_regions=cancer_regions,
                    ws_threshold=args.ws_threshold, laplacian_threshold=args.laplacian_threshold)
        wsi_res = process_raw(wsi=wsi, files_path=args.save_path)
        for item in recording:
            recording[item].append(wsi_res.get(item,np.nan))
    wsi_summary_df = pd.DataFrame.from_dict(recording)
    wsi_summary_df.to_csv(os.path.join(args.save_path, 'summaries.csv'),index=False)
        
    
        






