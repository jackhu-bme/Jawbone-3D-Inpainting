#!/bin/zsh
cd ~/MAE/TSVI3D-dev
conda activate tsvi3d
CUDA_VISIBLE_DEVICES=0,1,2,3 python train.py -c configs/TSVI_teeth_v9_l1_adv_only_v3.yaml --exp_name tsvi_teeth_v9_l1_adv_only_v3
#CUDA_VISIBLE_DEVICES=2,3 python train.py -c configs/TSVI_teeth_v7_l1_adv_only_v2.yaml --exp_name tsvi_teeth_v7_l1_adv_only_v2

