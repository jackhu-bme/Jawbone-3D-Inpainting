#!/bin/zsh
cd ~/MAE/TSVI3D-op
conda activate tsvi3d
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
CUDA_VISIBLE_DEVICES=6,7 python train.py -c configs/TSVI_bone_v15_v1.yaml --exp_name TSVI_bone_v15_v1
