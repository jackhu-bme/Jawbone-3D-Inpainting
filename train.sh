#!/bin/zsh
eval "$(conda shell.bash hook)"
cd ~/MAE/TSVI3D-sel
source activate tsvi3d
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
CUDA_VISIBLE_DEVICES=3,4 python train.py -c configs/TSVI_spine_down_4_v19_v6_recheck_nomlp_ps32_new_upsample.yaml --exp_name TSVI_spine_down_4_v19_v6_recheck_nomlp_ps32_new_upsample
