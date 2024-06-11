cd ~/MAE/TSVI3D-op
conda activate tsvi3d
CUDA_VISIBLE_DEVICES=2,3 python test.py -c configs/TSVI_jaw_down_2_v13_v1.yaml --exp_name tsvi_jaw_down_2_v13_v1_test \
--resume /home_ext2/pool/huyuqi/MAE/TSVI3D-op/ckpts/TSVI_jaw_down_2_v13_v1/models/epoch=6299-step=422800.ckpt