#!/bin/zsh
cd ~/MAE/TSVI3D-ref
conda activate tsvi3d
CUDA_VISIBLE_DEVICES=1,2,4,6 python train.py -c configs/TSVI_bone_v12_l1_adv_only_v1.yaml --exp_name tsvi_bone_v12_l1_adv_only_v1
#CUDA_VISIBLE_DEVICES=2,3 python train.py -c configs/TSVI_teeth_v7_l1_adv_only_v2.yaml --exp_name tsvi_teeth_v7_l1_adv_only_v2
#CUDA_VISIBLE_DEVICES=6,7 python train.py -c configs/TSVI_bone_v11_l1_adv_only_v2.yaml --exp_name tsvi_bone_v11_l1_adv_only_v2
