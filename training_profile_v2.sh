conda activate tsvi3d
cd ~/MAE/TSVI3D-dev
CUDA_VISIBLE_DEVICES=4,6 python training_profile_v2.py -c configs/TSVI_teeth_v7_profile.yaml --exp_name tsvi_teeth_v7_profile_5step