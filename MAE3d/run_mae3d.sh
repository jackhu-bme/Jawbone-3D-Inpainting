#CUDA_VISIBLE_DEVICES=2 python main.py \
#	configs/mae3d_teeth_ps_32_1gpu_without_pix_norm.yaml \
#	--run_name='mae3d_vit_base_teeth_reimplement_without_pix_norm'
#CUDA_VISIBLE_DEVICES=6 python main.py \
#	configs/mae3d_teeth_ps_32_1gpu_combined_vis.yaml \
#	--run_name='mae3d_vit_base_teeth_reimplement_combined_vis'
#CUDA_VISIBLE_DEVICES=6 python main.py \
#	configs/mae3d_teeth_strong_aug_partly_revised.yaml \
#	--run_name='mae3d_vit_base_teeth_strong_aug_partly_revised'
CUDA_VISIBLE_DEVICES=0 python main.py \
	configs/mae3d_teeth_strong_aug_adaptive_masking.yaml \
	--run_name='mae3d_teeth_strong_aug_adaptive_masking'
