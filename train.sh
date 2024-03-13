#!/bin/zsh
cd ~/MAE/TSVI3D-ref
conda activate tsvi3d
#CUDA_VISIBLE_DEVICES=0,1,2,3 python train.py -c configs/TSVI_bone_v12_l1_adv_only_v6_6.yaml --exp_name tsvi_bone_v12_l1_adv_only_v6_6
CUDA_VISIBLE_DEVICES=0,1,2,3 python train.py -c configs/TSVI_bone_v10_l1_adv_only_v1.yaml --exp_name tsvi_bone_v10_l1_adv_only_v1 \
--resume /home_ext2/pool/huyuqi/MAE/TSVI3D-ref/ckpts/tsvi_bone_v10_l1_adv_only_v1/models/epoch=4599-step=588802.ckpt
