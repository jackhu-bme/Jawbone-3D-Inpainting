#!/bin/zsh
cd ~/MAE/TSVI3D
conda activate tsvi3d
python train.py -c configs/TSVI_teeth_v1.yaml --exp_name tsvi_teeth_v1_vis

