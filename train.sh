#!/bin/zsh
cd ~/MAE/TSVI3D-op
conda activate tsvi3d
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
<<<<<<< HEAD
CUDA_VISIBLE_DEVICES=6,7 python train.py -c configs/TSVI_bone_v15_v1.yaml --exp_name TSVI_bone_v15_v1
=======
#CUDA_VISIBLE_DEVICES=0,1,2,3 python train.py -c configs/TSVI_bone_v12_l1_adv_only_v6_6.yaml --exp_name tsvi_bone_v12_l1_adv_only_v6_6
#CUDA_VISIBLE_DEVICES=0,1,2,3 python train.py -c configs/TSVI_bone_v10_l1_adv_only_v1.yaml --exp_name tsvi_bone_v10_l1_adv_only_v1 \
#--resume /home_ext2/pool/huyuqi/MAE/TSVI3D-ref/ckpts/tsvi_bone_v10_l1_adv_only_v1/models/epoch=4599-step=588802.ckpt
#CUDA_VISIBLE_DEVICES=0,1,2,3 python train.py -c configs/TSVI_teeth_v10_l1_adv_only_v1.yaml --exp_name tsvi_teeth_v10_l1_adv_only_v1
CUDA_VISIBLE_DEVICES=4,5 python train.py -c configs/TSVI_jaw_down_2_v13_v1.yaml --exp_name TSVI_jaw_down_2_v13_v1
>>>>>>> b32511f66bd456799e51af7d565548eacf6f870f
