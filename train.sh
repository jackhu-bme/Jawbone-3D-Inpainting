#!/bin/zsh
cd ~/MAE/TSVI3D-dev
conda activate tsvi3d
CUDA_VISIBLE_DEVICES=6,7 python train.py -c configs/TSVI_teeth_v5_l1_adv_only_v10.yaml --exp_name tsvi_teeth_v5_l1_adv_only_v10

