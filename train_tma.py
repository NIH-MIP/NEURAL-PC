#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Aug 19 13:51:45 2025

@author: chenz17
"""

import os
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.utils import shuffle
from PIL import Image
import json

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms as T

print('PyTorch Version: {}'.format(torch.__version__))
if torch.cuda.is_available():
    print("GPU available: {}".format(torch.cuda.get_device_name()))
    device = torch.device('cuda:0')
else:
    print("GPU unavailable")
    device = torch.device('cpu')
    


def train(epoch, tma_list, tma_labels, pre_features_path, model, optimizer, scheduler):
    subtype_code = torch.tensor([[1,0],[0,1],[1,1],[0,0]],dtype=torch.float,device=device)
    model.train()
    for tma in tma_list:
        optimizer.zero_grad()
        subtype = int(tma_labels.loc[tma]['Subtype'])-1
        y = subtype_code[subtype]
        pre_features = shuffle(torch.load(os.path.join(pre_features_path,tma+'.pt')))
        pre_features = pre_features.to(device)
        output = model.inference_on_pre_features(pre_features)
        loss = F.binary_cross_entropy_with_logits(output, y)
        loss.backward()
        optimizer.step()
    scheduler.step()
    
    
def val(tma_list, tma_labels, pre_features_path, model):
    subtype_code = torch.tensor([[1,0],[0,1],[1,1],[0,0]],dtype=torch.float,device=device)
    model.eval()
    y_pred = []
    y_true = []
    val_loss = []
    with torch.no_grad():
        for tma in tma_list:
            subtype = int(tma_labels.loc[tma]['Subtype'])-1
            pre_features = torch.load(os.path.join(pre_features_path,tma+'.pt')).to(device)
            output = model.inference_on_pre_features(pre_features)
            output_pred = torch.sigmoid(output)
            loss = F.binary_cross_entropy(output_pred,subtype_code[subtype])
            y_true.append(subtype_code[subtype].cpu().numpy())
            y_pred.append(output_pred.cpu().numpy())
            val_loss.append(loss.item())
    val_loss = np.mean(val_loss)
    y_pred = np.vstack(y_pred)
    y_true = np.vstack(y_true)
    return (y_true, y_pred, val_loss)


def train_val_split(split_json, fold):
    with open(split_json, 'r') as f:
        train_val_list = json.load(f)
    val_list = train_val_list[fold]
    train_list = []
    for i,l in enumerate(train_val_list):
        if i!=fold:
            train_list += l
    return (train_list, val_list)


if __name__=="__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='MIL for AR/NE, 5-CV')
    parser.add_argument("--split-json", type=str, default="")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--pre-features-path", type=str, default=os.path.join('/lscratch',os.environ['SLURM_JOBID'],'tma_pre_features'))
    parser.add_argument("--tma-labels", type=str, default="csv_files/fhcrc_core_splits_v2.xlsx")
    parser.add_argument("--dictionary", type=str, default="trained_weights/dictionary.pt")
    parser.add_argument("--encoder-weights", type=str, default="trained_weights/CAER_NO_DECODER.pth")
    #parser.add_argument("--bag-size", type=int, default=128)
    parser.add_argument("--hidden-dim", type=int, default=2048)
    parser.add_argument("--num-heads", type=int, default=1)
    parser.add_argument("--save-path", type=str, default=os.path.join('/lscratch',os.environ['SLURM_JOBID']))
    parser.add_argument("--total-epoch", type=int, default=40)
    parser.add_argument("--lr", type=float, default=1e-5)
    
    args = parser.parse_args()
    
    # Initialize model
    from model_components.CAE_components import Encoder,Feature_Projector,Attention_Module,NEURAL_PCA
    encoder = Encoder()
    m_projector = Feature_Projector(in_features=16*16*16,n_atoms=1600)
    hc_projector = Feature_Projector(in_features=16*16*16,n_atoms=300)
    dictionary = torch.load(args.dictionary, map_location=torch.device('cpu'))
    attn_clf = Attention_Module(in_features=1600,embed_dim=args.hidden_dim,num_heads=args.num_heads)
    checkpoint = torch.load(args.encoder_weights, map_location=torch.device('cpu'))
    encoder.load_state_dict(checkpoint['encoder_state_dict'])
    m_projector.load_state_dict(checkpoint['m_projector_state_dict'])
    hc_projector.load_state_dict(checkpoint['hc_projector_state_dict'])
    
    neural_pca = NEURAL_PCA(encoder=encoder, m_projector=m_projector, hc_projector=hc_projector,
                            attn_clf=attn_clf, dictionary=dictionary)
    neural_pca = neural_pca.to(device)
    
    # optimizer
    optimizer = torch.optim.Adam([{'params': neural_pca.parameters(),'lr': args.lr}])
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.975) # You may want to change this
    
    tma_labels = pd.read_excel(args.tma_labels, index_col=3)
    
    
    train_list, val_list = train_val_split(split_json=args.split_json,fold=args.fold)
    print('Fold {}, Training cores {}, Validation cores {}'.format(args.fold,
                                                                   len(train_list),
                                                                   len(val_list)))
    
    best_loss = 100.0
    save_flag = -1
    for epoch in range(1,args.total_epoch+1):
        train_list = shuffle(train_list)
        train(epoch=epoch,tma_list=train_list,tma_labels=tma_labels,
              pre_features_path=args.pre_features_path,
              model=neural_pca,optimizer=optimizer,scheduler=scheduler)
        y_true, y_pred, val_loss = val(tma_list=val_list,tma_labels=tma_labels,
                                       pre_features_path=args.pre_features_path,model=neural_pca)
        auc_ar = roc_auc_score(y_true[:,0],y_pred[:,0])
        auc_ne = roc_auc_score(y_true[:,1],y_pred[:,1])
        if val_loss<best_loss:
            best_loss = val_loss
            PATH = os.path.join(args.save_path, 'NEURAL_PCA_'+str(args.fold)+'.pth')
            torch.save({'model_state_dict':neural_pca.state_dict()},PATH)
            print('Weights saved at epoch {}, val loss {:.4f}, auc_ar {:.4f}, auc_ne {:.4f}'.format(epoch,
                                                                                                    val_loss,auc_ar,auc_ne))
            save_flag = epoch
        if epoch-save_flag>=5 and epoch>=20:
            break
    
    
    
    
    
    
    
    
    