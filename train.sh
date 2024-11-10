#!/bin/zsh
eval "$(conda shell.bash hook)"
cd ~/MAE/TSVI3D-sel
source activate tsvi3d
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
CUDA_VISIBLE_DEVICES=0,1 python train.py -c configs/TSVI_spine_debug_gan_only_unet_adam_beta5.yaml --exp_name TSVI_spine_debug_gan_only_unet_adam_beta5