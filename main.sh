#!/bin/bash

module load python
source neural_pca_env/bin/activate

# CAER pretraining
python pretrain.py --num-workers 8 --batch-size 100 --parallelism --total-epoch 20

# TMA pre feature extraction
python tma_pre_feature_extraction.py --saved-weights /lscratch/$SLURM_JOBID/CAER_NO_DECODER.pth

# Training on TMA
for ((FOLD=0;FOLD<=4;FOLD++)); do
    python train_tma.py --split-json json_files/train_val_folds.json --fold $FOLD
done

# Testing on TMA
for weights in /lscratch/$SLURM_JOBID/NEURAL_PCA*.pth; do
    python test_tma.py --weights $weights
done