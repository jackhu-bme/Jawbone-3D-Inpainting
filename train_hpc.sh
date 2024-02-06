#!/bin/bash
cd /dssg/home/acct-bmezlc/bmezlc-user4/huyuqi/MAE/TSVI3D-ref
eval "$(conda shell.bash hook)"
export CUDA_DEVICE_ORDER="PCI_BUS_ID"
conda activate tsvi3d
python train.py -c configs/TSVI_teeth_v7_l1_adv_only_v1.yaml --exp_name tsvi_teeth_v7_l1_adv_only_v1
