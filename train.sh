#!/bin/zsh
cd ~/MAE/TSVI3D
conda activate tsvi3d
python train.py -c configs/TSVI_teeth_debug.yaml --exp_name tsvi_teeth_try1_v0.1_l1_only

