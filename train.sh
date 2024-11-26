#!/bin/zsh
eval "$(conda shell.bash hook)"
cd ~/MAE/TSVI3D_Unet
source activate tsvi3d
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
CUDA_VISIBLE_DEVICES=2,3 python train.py -c configs/unet_jaw_down_2_re_op_2_in_disc.yaml --exp_name unet_jaw_down_2_re_op_2_in_disc