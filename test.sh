cd ~/MAE/TSVI3D-sel
conda activate tsvi3d
CUDA_VISIBLE_DEVICES=0,1 python test.py -c configs/TSVI_jaw_down_2_v18_v1.yaml --exp_name tsvi_jaw_down_2_v18_v1_test_623000 \
--resume /mnt/ssd_storage/huyuqi/MAE/TSVI3D-sel/ckpts/TSVI_jaw_down_2_v18_v1/models/epoch=8899-step=623000.ckpt