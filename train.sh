#!/bin/zsh
cd ~/MAE/TSVI3D
conda activate tsvi3d
#CUDA_VISIBLE_DEVICES=2,3 python train.py -c configs/TSVI_teeth_v2.yaml --exp_name tsvi_teeth_v2_with_ffc
python train.py -c configs/TSVI_teeth_v1_no_ema_l1_only_nearest.yaml --exp_name tsvi_teeth_v1_no_ema_l1_only_nearest

