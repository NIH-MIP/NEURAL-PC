#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Aug 19 11:14:13 2025

@author: chenz17
"""

import time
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
#from torchmetrics.functional.image import structural_similarity_index_measure as ssim


print('PyTorch version: {}'.format(torch.__version__))
if torch.cuda.is_available():
    print('GPU available: {}'.format(torch.cuda.get_device_name(0)))
    device = torch.device('cuda:0')
else:
    print('GPU unavailable')
    device = torch.device('cpu')


class TMA_Bag(Dataset):
    def __init__(self, tiles_path, tma_df, transform=None):
        self.tiles_path = tiles_path
        self.df = tma_df
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.to_list()
        img_file,coord_x,coord_y,tma = self.df.iloc[idx][['file','coord_x','coord_y','tma']]
        img = Image.open(os.path.join(self.tiles_path,tma,img_file)).convert('RGB')
        if self.transform:
            img = self.transform(img)
        return {'img':img,'coord_x':coord_x,'coord_y':coord_y}


if __name__=="__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="TMA pre-feature extraction")
    parser.add_argument("--tiles-path", type=str, default="/data/MIP/harmon-lab/mpca/tiles/tmas_20x_250")
    parser.add_argument("--train-csv-file", type=str, default="csv_files/combined_tiles_core.csv")
    parser.add_argument("--test-csv-file", type=str, default="csv_files/test_tiles_core.csv")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--ws", type=float, default=0.45)
    
    parser.add_argument("--save-path", type=str, default=os.path.join('/lscratch',os.environ['SLURM_JOBID'],'tma_pre_features'))
    
    parser.add_argument("--saved-weights", type=str, default="trained_weights/CAER_NO_DECODER.pth")
    parser.add_argument("--parallelism", action="store_true")
    
    args = parser.parse_args()


    # Initialize model
    from model_components.CAE_components import Encoder
    encoder = Encoder()
    checkpoint = torch.load(args.saved_weights)
    encoder.load_state_dict(checkpoint['encoder_state_dict'])
    if torch.cuda.device_count()>1 and args.parallelism:
        print('{} GPUs will be used'.format(torch.cuda.device_count()))
        encoder = nn.DataParallel(encoder)
    else:
        print('Single GPU will be used.')
    encoder = encoder.to(device)
    for param in encoder.parameters():
        param.requires_grad = False
    encoder.eval()
    
    train_df = pd.read_csv(args.train_csv_file,usecols=['file','ws','coord_x','coord_y','tma'])
    train_df = train_df.loc[train_df['ws']<args.ws]
    test_df = pd.read_csv(args.test_csv_file,usecols=['file','ws','coord_x','coord_y','tma'])
    test_df = test_df.loc[test_df['ws']<args.ws]
    tma_list = list(set(train_df['tma'])) + list(set(test_df['tma']))
    print('Total number of TMA: {}'.format(len(tma_list)))
    
    os.makedirs(args.save_path, exist_ok=True)
    transform = T.Compose([T.Resize(256),T.ToTensor(),T.Normalize((0.623,0.459,0.582), (0.214,0.227,0.190))])
    print('Feature extraction starts at {}'.format(time.ctime()))
    with torch.no_grad():
        for tma in tma_list:
            tma_df = train_df.loc[train_df['tma']==tma]
            if len(tma_df)==0:
                tma_df = test_df.loc[test_df['tma']==tma]
            tma_dataset = TMA_Bag(tiles_path=args.tiles_path,tma_df=tma_df, transform=transform)
            tma_dataloader = DataLoader(tma_dataset,batch_size=32,shuffle=True,
                                        num_workers=args.num_workers,drop_last=False)
            num_tiles = len(tma_dataset)
            tma_pre_features = torch.zeros((num_tiles,16,16,16),dtype=torch.float,device=device)
            coords = torch.zeros((num_tiles,2))
            for i,sample in enumerate(tma_dataloader):
                img = sample['img'].to(device)
                batch_len = len(img)
                tma_pre_features[i*32:i*32+batch_len,:,:,:] = encoder(img)
                coords[i*32:i*32+batch_len,0] = sample['coord_x']
                coords[i*32:i*32+batch_len,1] = sample['coord_y']
            torch.save(tma_pre_features.cpu(), os.path.join(args.save_path,tma+'.pt'))
            torch.save(coords, os.path.join(args.save_path,tma+'_coords.pt'))
            
    print('Feature extraction ends at {}'.format(time.ctime()))







