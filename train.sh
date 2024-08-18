#!/bin/zsh
eval "$(conda shell.bash hook)"
cd ~/MAE/TSVI3D-sel
source activate tsvi3d
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
CUDA_VISIBLE_DEVICES=0,1,2,3 python train.py -c configs/TSVI_jaw_down_2_v20_v2_rep_debug5.yaml --exp_name TSVI_jaw_down_2_v20_v2_rep_debug5
