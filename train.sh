#!/bin/zsh
eval "$(conda shell.bash hook)"
cd ~/MAE/TSVI3D-sel
source activate tsvi3d
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
CUDA_VISIBLE_DEVICES=4 python train.py -c configs/reop_TSVI_jaw_down_2_v20_v1.yaml --exp_name reop_TSVI_jaw_down_2_v20_v1
