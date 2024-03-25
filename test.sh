cd ~/MAE/TSVI3D-ref
conda activate tsvi3d
#CUDA_VISIBLE_DEVICES=5 python test.py -c configs/TSVI_bone_v10_l1_adv_only_v1.yaml --exp_name tsvi_bone_v10_l1_adv_only_v1 \
#--resume /home_ext2/pool/huyuqi/MAE/TSVI3D-ref/ckpts/tsvi_bone_v10_l1_adv_only_v1_resume/models_backup/epoch=5999-step=768002.ckpt
#CUDA_VISIBLE_DEVICES=5,6 python test.py -c configs/TSVI_bone_v10_l1_adv_only_v1_test.yaml --exp_name tsvi_bone_v10_l1_adv_only_v1_test_5999 \
#--resume /home_ext2/pool/huyuqi/MAE/TSVI3D-ref/ckpts/tsvi_bone_v10_l1_adv_only_v1_resume/models_backup/epoch=5999-step=768002.ckpt
#CUDA_VISIBLE_DEVICES=5,6 python test.py -c configs/TSVI_bone_v10_l1_adv_only_v1_test_bigger.yaml --exp_name tsvi_bone_v10_l1_adv_only_v1_test_bigger_5999 \
#--resume /home_ext2/pool/huyuqi/MAE/TSVI3D-ref/ckpts/tsvi_bone_v10_l1_adv_only_v1_resume/models_backup/epoch=5999-step=768002.ckpt
CUDA_VISIBLE_DEVICES=2,3 python test.py -c configs/TSVI_bone_v10_l1_adv_only_v1_test_bigger_ddh.yaml --exp_name tsvi_bone_v10_l1_adv_only_v1_test_bigger_ddh \
--resume /mnt/INSPUR_storage/huyuqi/MAE/TSVI3D-ref/ckpts/tsvi_bone_v10_l1_adv_only_v1_resume/models/epoch=6599-step=844802.ckpt