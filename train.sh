#!/bin/zsh
eval "$(conda shell.bash hook)"
cd ~/MAE/TSVI3D-sel
source activate tsvi3d
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
CUDA_VISIBLE_DEVICES=1,2 python train.py -c configs/TSVI_spine_debug_new_up_no_grad_acc_spnorm.yaml \
 --exp_name TSVI_spine_debug_new_up_no_grad_acc_spnorm
