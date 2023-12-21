#!/bin/zsh
cd ~/MAE/TSVI3D
conda activate tsvi3d
python train.py -c configs/TSVI_teeth_v1_no_ema.yaml --exp_name tsvi_teeth_try1_no_ema

