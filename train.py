import argparse
import os

from pytorch_lightning import Trainer, loggers
from pytorch_lightning.callbacks import ModelCheckpoint, RichProgressBar

from TSVI.data.med_datamodules import Inpaint3DDataModule

from TSVI.models.inpaint_model import Inpaint3DModel
from TSVI.networks.tsvi import create_networks
from TSVI.networks.generator import create_sub_volume_sampler, create_coord_embedder
from TSVI.utils.parse_config import ConfigParser

import torch
import numpy as np
import random


def main(args, config):
    ckpt_callback = ModelCheckpoint(f'ckpts/{args.exp_name}/models', every_n_epochs=config['trainer']['ckpt_epoch'], save_top_k=-1)
    bar_callback = RichProgressBar(refresh_rate=1)

    save_log_dir = config["env"]["save_log_dir"]
    os.makedirs(save_log_dir, exist_ok=True)

    offline = True if args.debug else False
    log_model = False # no model logging as the model is too large and storage is not enough

    logger = loggers.WandbLogger(
        name=args.exp_name,
        project='tsvi_for_3d_inpainting',
        save_dir=save_log_dir,
        offline=offline,
        log_model=log_model)

    train_sampler = create_sub_volume_sampler(config["model"]["Generator"]["Sampler"]["training"])
    # currently only the training part is refactored to achieve better performance, but the testing part is not refactored
    # test_sampler = create_sub_volume_sampler(config["model"]["Generator"]["Sampler"]["testing"])

    embedder = create_coord_embedder(config["model"]["Generator"]["CoordEmbedder"])

    tsvi_networks = create_networks(config["model"])
    inpaint_3d_data = Inpaint3DDataModule(config["datamodule"], train_sampler=train_sampler, embedder=embedder)

    model = Inpaint3DModel(tsvi_networks, config, 'ckpts/' + args.exp_name)
    if model.ema_config["use_ema"]:
        model.reset_ema()

    if config["trainer"]["watch_model_freq"] > 0:
        logger.watch(model, log='all', log_freq=config["trainer"]["watch_model_freq"], log_graph=True)


    num_sanity_val_steps = 0 if config['trainer']['fast_dev_run'] else 5

    train_precision = config['trainer'].get('train_precision', 32)

    trainer = Trainer(max_steps=config['trainer']['total_step'],
                      callbacks=[ckpt_callback, bar_callback],
                      logger=logger,
                      devices=config['env']['gpus'],
                      log_every_n_steps=config['trainer']['logging_every'],
                      num_sanity_val_steps=num_sanity_val_steps,  # set val test before the training
                      # val_check_interval=config['trainer']['eval_period'],
                      check_val_every_n_epoch=config['trainer']['eval_epoch'],
                      benchmark=True,
                      accelerator='cuda',  # if args.num_gpus > 1 else None,
                      detect_anomaly=args.debug,
                      precision=train_precision,
                      strategy="ddp_find_unused_parameters_true")

    torch.set_float32_matmul_precision(config["env"]["torch_float32_mul_precision"])

    trainer.fit(model, datamodule=inpaint_3d_data, ckpt_path=args.resume)


if __name__ == "__main__":
    # todo: support the CLI function in pytorch_lightning in the future
    args = argparse.ArgumentParser(description='PyTorch Template')
    args.add_argument('-c', '--config', default=None, type=str,
                      help='config file path (default: None)')
    args.add_argument('-e', '--exp_name', default=None, type=str)
    args.add_argument('-r', '--resume', default=None, type=str)
    args.add_argument('-d', '--debug', action='store_true')
    args = args.parse_args()

    config = ConfigParser.from_args(args, mkdir=True)
    SEED = 123
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

    # torch.autograd.set_detect_anomaly(True)
    np.random.seed(SEED)
    random.seed(SEED)

    args.num_gpus = len(config['env']['gpus'])

    main(args, config)
