# test the mae 3d patch size 32
#CUDA_VISIBLE_DEVICES=3 python test.py \
#	configs/mae3d_teeth_ps_32_1gpu_combined_vis.yaml \
#	--run_name=mae3d_vit_base_teeth_test_combined_vis \
#	--checkpoint=/home_ext2/pool/huyuqi/MAE/MAE3d_original/outputs/mae3d_vit_base_teeth_modified/ckpts/checkpoint_0599.pth.tar
## test the mae 3d patch size 32
#CUDA_VISIBLE_DEVICES=2 python test.py \
#	configs/mae3d_teeth_ps_32_1gpu_combined_vis.yaml \
#	--run_name=mae3d_vit_base_teeth_test_combined_vis \
#	--checkpoint=./outputs/mae3d_vit_base_teeth_strong_aug_partly_revised/ckpts/checkpoint_0699.pth.tar

CUDA_VISIBLE_DEVICES=3 python test.py \
  configs/mae3d_teeth_strong_aug_adaptive_masking.yaml \
    --run_name=mae3d_vit_base_teeth_test_adaptive \
      --checkpoint=./outputs/mae3d_vit_base_teeth_strong_aug_partly_revised/ckpts/checkpoint_0699.pth.tar

