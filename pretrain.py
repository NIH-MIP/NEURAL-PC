#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Aug 18 15:12:17 2025

@author: chenz17
"""

import os
import numpy as np
#from skimage.io import imread
#from skimage import color
import pandas as pd
#import random
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms as T
from torchmetrics.functional.image import structural_similarity_index_measure as ssim

from model_components.CAE_components import Encoder, Decoder, Feature_Projector, Handcrafted_Decoder, CAER

print('PyTorch version: {}'.format(torch.__version__))
if torch.cuda.is_available():
    print('GPU available: {}'.format(torch.cuda.get_device_name(0)))
    device = torch.device('cuda:0')
else:
    print('GPU unavailable')
    device = torch.device('cpu')
    

class Tiles_TMA(Dataset):
    def __init__(self, tiles_path, csv_file, ws, feature_names, transform=None):
        
        self.tiles_path = tiles_path
        self.tiles = pd.read_csv(csv_file)
        self.tiles = self.tiles.loc[self.tiles['ws']<ws]
        self.transform = transform
        # Normalizing features
        self.feature_names = feature_names
        self.tiles[feature_names] = (self.tiles[feature_names] - self.tiles[feature_names].mean())/self.tiles[feature_names].std()

    def __len__(self):
        return len(self.tiles)

    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.to_list()

        img_file,coord_x,coord_y = self.tiles.iloc[idx][['file','coord_x','coord_y']]
        tma = img_file.split('_')[0]
        hc_features = np.array(self.tiles.iloc[idx][self.feature_names],dtype=np.float32)
        
        img = Image.open(os.path.join(self.tiles_path,tma,img_file+'_.png')).convert('RGB')

        if self.transform:
            img = self.transform(img)

        return {'img':img,'hc_features':hc_features,'coord_x':coord_x,'coord_y':coord_y}



def train(epoch, dataloader, model, optimizer, scheduler, noise_level=0.2):
    channel_normalizer = T.Normalize((0.623,0.459,0.582), (0.214,0.227,0.190))
    model.train()
    img_loss_log = []
    ssim_loss_log = []
    hc_loss_log = []    
    for i,sample in enumerate(dataloader):
        optimizer.zero_grad()
        img = sample['img'].to(device)
        hc = sample['hc_features'].to(device)
        batch_size = len(hc)
        b = torch.bernoulli(torch.ones(batch_size,1,1,1,device=device)*0.5)
        img_noisy = img + noise_level*torch.randn_like(img,device=device)*b
        img_reconstruct, hc_reconstruct = model(channel_normalizer(img_noisy))
        # loss functions
        loss_reconstruction = F.mse_loss(img, img_reconstruct)
        loss_ssim = 1. - ssim(img, img_reconstruct, data_range=1.0)
        loss_hc = F.mse_loss(hc_reconstruct, hc)
        loss = loss_hc + loss_reconstruction + 0.3*loss_ssim
        
        loss.backward()
        optimizer.step()
        
        img_loss_log.append(loss_reconstruction.item())
        ssim_loss_log.append(loss_ssim.item())
        hc_loss_log.append(loss_hc.item())
    scheduler.step()
    print('Training epoch {}, Img MSE {:.4f}, SSIM {:.4f}, HC MSE {:.4f}'.format(epoch, 
                                                                        np.mean(img_loss_log),
                                                                        np.mean(ssim_loss_log),
                                                                        np.mean(hc_loss_log)))
    

def val(epoch, dataloader, model):
    channel_normalizer = T.Normalize((0.623,0.459,0.582), (0.214,0.227,0.190))
    model.eval()
    img_loss_log = []
    ssim_loss_log = []
    hc_loss_log = [] 
    with torch.no_grad():
        for i,sample in enumerate(dataloader):
            img = sample['img'].to(device)
            hc = sample['hc_features'].to(device)
            img_reconstruct, hc_reconstruct = model(channel_normalizer(img))
            # loss functions
            loss_reconstruction = F.mse_loss(img, img_reconstruct)
            loss_ssim = 1. - ssim(img, img_reconstruct, data_range=1.0)
            loss_hc = F.mse_loss(hc_reconstruct, hc)
            
            img_loss_log.append(loss_reconstruction.item())
            ssim_loss_log.append(loss_ssim.item())
            hc_loss_log.append(loss_hc.item())
    print('Validation, Img MSE {:.4f}, SSIM {:.4f}, HC MSE {:.4f}'.format(np.mean(img_loss_log),
                                                                          np.mean(ssim_loss_log),
                                                                          np.mean(hc_loss_log)))
    return (np.mean(img_loss_log),np.mean(ssim_loss_log),np.mean(hc_loss_log))
            



if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="CAER pretraining")
    parser.add_argument("--tiles-path", type=str, default="/data/MIP/harmon-lab/mpca/tiles/tmas_20x_250")
    parser.add_argument("--train-csv-file", type=str, default="csv_files/handcrafted_train.csv")
    parser.add_argument("--val-csv-file", type=str, default="csv_files/handcrafted_val.csv")
    parser.add_argument("--feature-names", type=str, default="json_files/feature_names.json")
    parser.add_argument("--dictionary", type=str, default="trained_weights/dictionary.pt")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--ws", type=float, default=0.45)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--hc-embedded-dim", type=int, default=300)
    parser.add_argument("--m-embedded-dim", type=int, default=1600)
    parser.add_argument("--latent", type=int, default=1600)
    parser.add_argument("--save-path", type=str, default=os.path.join('/lscratch',os.environ['SLURM_JOBID']))
    parser.add_argument("--total-epoch", type=int, default=15)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--saved-weights", type=str, default="")
    parser.add_argument("--parallelism", action="store_true")
    
    args = parser.parse_args()
    
    # HC feature names are stored in a json file
    import json
    with open(args.feature_names,'r') as f:
        feature_names = json.load(f)
    
    train_transform = T.Compose([T.RandomHorizontalFlip(p=0.5),
                                 T.RandomVerticalFlip(p=0.5),T.Resize(256),T.ToTensor()])
    train_dataset = Tiles_TMA(tiles_path=args.tiles_path,csv_file=args.train_csv_file, ws=args.ws,
                              feature_names=feature_names,transform=train_transform)
    train_dataloader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True,
                                  num_workers=args.num_workers,drop_last=False)
    
    val_transform = T.Compose([T.Resize(256),T.ToTensor()])
    val_dataset = Tiles_TMA(tiles_path=args.tiles_path,csv_file=args.val_csv_file, ws=args.ws,
                            feature_names=feature_names,transform=val_transform)
    val_dataloader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=True,
                                num_workers=args.num_workers,drop_last=False)
    
    # Model components
    encoder = Encoder()
    m_projector = Feature_Projector(in_features=16*16*16,n_atoms=args.m_embedded_dim)
    hc_projector = Feature_Projector(in_features=16*16*16,n_atoms=args.hc_embedded_dim)
    img_decoder = Decoder(latent_dim=args.latent)
    hc_decoder = Handcrafted_Decoder(latent_dim=args.latent,hidden_dim=400,out_features=len(feature_names))
    if os.path.isfile(args.dictionary):
        dictionary = torch.load(args.dictionary, map_location=torch.device('cpu'))
    else:
        dictionary = None
    
    model = CAER(encoder=encoder, m_projector=m_projector, hc_projector=hc_projector,
                 img_decoder=img_decoder, hc_decoder=hc_decoder,
                 hc_embedded_dim=args.hc_embedded_dim, m_embedded_dim=args.m_embedded_dim,
                 latent=args.latent, dictionary=dictionary)
    if os.path.isfile(args.saved_weights):
        checkpoint = torch.load(args.saved_weights)
        model.load_state_dict(checkpoint['model_state_dict'])
        print('Model weights loaded from {}'.format(args.saved_weights))
    
    if torch.cuda.device_count()>1 and args.parallelism:
        print('{} GPUs will be used'.format(torch.cuda.device_count()))
        model = nn.DataParallel(model)
        multi_gpu_flag = True
    else:
        print('Single GPU will be used.')
        multi_gpu_flag = False
    model = model.to(device)
    optimizer = torch.optim.Adam([{'params': model.parameters(),'lr': args.lr}])
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.985) # You may want to change this
    
    for epoch in range(1, args.total_epoch+1):
        train(epoch=epoch, dataloader=train_dataloader, model=model, 
              optimizer=optimizer, scheduler=scheduler)
        val_img_mse, val_ssim, val_hc_mse = val(epoch=epoch, dataloader=val_dataloader, model=model)
        CAER_PATH = os.path.join(args.save_path,'CAER.pth')
        CAER_NO_DECODER = os.path.join(args.save_path,'CAER_NO_DECODER.pth')
        if multi_gpu_flag:
            torch.save({'model_state_dict':model.module.state_dict()},CAER_PATH)
            torch.save(
                {'encoder_state_dict':model.module.encoder.state_dict(),
                 'm_projector_state_dict':model.module.m_projector.state_dict(),
                 'hc_projector_state_dict':model.module.hc_projector.state_dict()},
                CAER_NO_DECODER
            )
        else:
            torch.save({'model_state_dict':model.state_dict()},CAER_PATH)
            torch.save(
                {'encoder_state_dict':model.encoder.state_dict(),
                 'm_projector_state_dict':model.m_projector.state_dict(),
                 'hc_projector_state_dict':model.hc_projector.state_dict()},
                CAER_NO_DECODER
            )
        if val_img_mse<0.008 and val_ssim<0.45 and val_hc_mse<0.35:
            print('Training stopped at epoch {}'.format(epoch))
            break
    







