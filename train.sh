#!/bin/zsh
cd ~/MAE/TSVI3D-dev
conda activate tsvi3d
python train.py -c configs/TSVI_teeth_debug_v4.yaml --exp_name tsvi_teeth_debug_v4

