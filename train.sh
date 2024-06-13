#!/bin/zsh
cd ~/MAE/TSVI3D-op
conda activate tsvi3d
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
CUDA_VISIBLE_DEVICES=0,1,2,3 python train.py -c configs/TSVI_jaw_down_2_v16_v1.yaml --exp_name TSVI_jaw_down_2_v136_v1
