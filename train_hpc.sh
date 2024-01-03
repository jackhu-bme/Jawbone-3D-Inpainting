cd /dssg/home/acct-bmezlc/bmezlc-user4/huyuqi/MAE/TSVI3D-dev
eval "$(conda shell.bash hook)"
export CUDA_DEVICE_ORDER="PCI_BUS_ID"
conda activate tsvi3d
python train.py -c configs/TSVI_teeth_v4.yaml --exp_name tsvi_teeth_v4
