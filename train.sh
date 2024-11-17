#!/bin/zsh
eval "$(conda shell.bash hook)"
cd ~/MAE/TSVI3D-Unet
source activate tsvi3d
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
CUDA_VISIBLE_DEVICES=0,1 python train.py -c configs/unet_spine_gan_only_re_op.yaml --exp_name unet_spine_gan_only_re_op