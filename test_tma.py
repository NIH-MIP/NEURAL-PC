#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Aug 19 17:20:54 2025

@author: chenz17
"""

import os
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
#from sklearn.utils import shuffle
#from PIL import Image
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


# from train_tma.py
def val(tma_list, tma_labels, pre_features_path, model):
    subtype_code = torch.tensor([[1,0],[0,1],[1,1],[0,0]],dtype=torch.float,device=device)
    model.eval()
    y_pred = []
    y_true = []
    with torch.no_grad():
        for tma in tma_list:
            subtype = int(tma_labels.loc[tma]['Subtype'])-1
            pre_features = torch.load(os.path.join(pre_features_path,tma+'.pt')).to(device)
            output = model.inference_on_pre_features(pre_features)
            output_pred = torch.sigmoid(output)
            #loss = F.binary_cross_entropy(output_pred,subtype_code[subtype])
            y_true.append(subtype_code[subtype].cpu().numpy())
            y_pred.append(output_pred.cpu().numpy())
    y_pred = np.vstack(y_pred)
    y_true = np.vstack(y_true)
    d = {'TMA':tma_list, 'AR':y_true[:,0], 'NE':y_true[:,1], 'AR_pred':y_pred[:,0], 'NE_pred':y_pred[:,1]}
    return (y_true, y_pred, pd.DataFrame(data=d))
    

if __name__=="__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Testing on TMA')
    parser.add_argument("--test-tma-json", type=str, default="json_files/test_tma.json")
    parser.add_argument("--pre-features-path", type=str, default=os.path.join('/lscratch',os.environ['SLURM_JOBID'],'tma_pre_features'))
    parser.add_argument("--tma-labels", type=str, default="csv_files/fhcrc_core_splits_v2.xlsx")
    parser.add_argument("--dictionary", type=str, default="trained_weights/dictionary.pt")
    #parser.add_argument("--bag-size", type=int, default=128)
    parser.add_argument("--hidden-dim", type=int, default=2048)
    parser.add_argument("--num-heads", type=int, default=1)
    parser.add_argument("--weights", type=str, default="trained_weights/NEURAL_PCA.pth")
    parser.add_argument("--save-path", type=str, default=os.path.join('/lscratch',os.environ['SLURM_JOBID']))

    
    args = parser.parse_args()
    
    # Initialize model
    from model_components.CAE_components import Encoder,Feature_Projector,Attention_Module,NEURAL_PCA
    encoder = Encoder()
    m_projector = Feature_Projector(in_features=16*16*16,n_atoms=1600)
    hc_projector = Feature_Projector(in_features=16*16*16,n_atoms=300)
    dictionary = torch.load(args.dictionary, map_location=torch.device('cpu'))
    attn_clf = Attention_Module(in_features=1600,embed_dim=args.hidden_dim,num_heads=args.num_heads)
    
    neural_pca = NEURAL_PCA(encoder=encoder, m_projector=m_projector, hc_projector=hc_projector,
                            attn_clf=attn_clf, dictionary=dictionary)
    
    checkpoint = torch.load(args.weights)
    neural_pca.load_state_dict(checkpoint['model_state_dict'])
    neural_pca = neural_pca.to(device)
    
    tma_labels = pd.read_excel(args.tma_labels, index_col=3)
    
    with open(args.test_tma_json,'r') as f:
        test_list = json.load(f)
        
    #from train_tma import val

    y_true, y_pred, test_tma_df = val(tma_list=test_list, tma_labels=tma_labels,
                                      pre_features_path=args.pre_features_path, model=neural_pca)
    
    auc_ar = roc_auc_score(y_true[:,0],y_pred[:,0])
    auc_ne = roc_auc_score(y_true[:,1],y_pred[:,1])
    aucpr_ar = average_precision_score(y_true[:,0],y_pred[:,0])
    aucpr_ne = average_precision_score(y_true[:,1],y_pred[:,1])
    
    print('Test AUCROC for AR+: {:.6f}'.format(auc_ar))
    print('Test AUCROC for NE+: {:.6f}'.format(auc_ne))
    print('Test AUCPRC for AR+: {:.6f}'.format(aucpr_ar))
    print('Test AUCPRC for NE+: {:.6f}'.format(aucpr_ne))

    test_tma_df.to_csv(os.path.join(args.save_path, 'test_tma.csv'),index=False)
    
    
    
    
    
    
    