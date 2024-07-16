#!/bin/zsh
cd ~/MAE/TSVI3D-sel
conda activate tsvi3d
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
CUDA_VISIBLE_DEVICES=4 python train.py -c configs/TSVI_jaw_down_2_v19_v5_rep_debug3.yaml --exp_name TSVI_jaw_down_2_v19_v5_rep_debug3
CUDA_VISIBLE_DEVICES=5 python train.py -c configs/TSVI_jaw_down_2_v19_v6_rep_debug3.yaml --exp_name TSVI_jaw_down_2_v19_v6_rep_debug3
