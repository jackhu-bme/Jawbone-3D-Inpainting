#!/bin/bash

#SBATCH --ntasks-per-node=2
#SBATCH --cpus-per-task=10

cd /dssg/home/acct-bmezlc/bmezlc-user4/huyuqi/MAE/TSVI3D-sel
eval "$(conda shell.bash hook)"
export CUDA_DEVICE_ORDER="PCI_BUS_ID"
conda activate tsvi3d
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=0,1
python train.py -c configs/TSVI_jaw_down_2_v20_v2_rep_debug1.yaml --exp_name TSVI_jaw_down_2_v20_v2_rep_debug1