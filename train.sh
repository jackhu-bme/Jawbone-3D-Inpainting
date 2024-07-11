#!/bin/zsh
cd ~/MAE/TSVI3D-sel
conda activate tsvi3d
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
CUDA_VISIBLE_DEVICES=4 python train.py -c configs/TSVI_jaw_down_2_v18_v1_rep_debug3.yaml --exp_name TSVI_jaw_down_2_v18_v1_rep_debug3
CUDA_VISIBLE_DEVICES=5 python train.py -c configs/TSVI_jaw_down_2_v18_v1_rep_debug4.yaml --exp_name TSVI_jaw_down_2_v18_v1_rep_debug4
CUDA_VISIBLE_DEVICES=6 python train.py -c configs/TSVI_jaw_down_2_v18_v1_rep_debug5.yaml --exp_name TSVI_jaw_down_2_v18_v1_rep_debug5
CUDA_VISIBLE_DEVICES=7 python train.py -c configs/TSVI_jaw_down_2_v18_v1_rep_debug6.yaml --exp_name TSVI_jaw_down_2_v18_v1_rep_debug6
