import torch
import torchvision.models as models
from torch.profiler import profile, record_function, ProfilerActivity

import argparse
import os

from pytorch_lightning import Trainer, loggers
from pytorch_lightning.callbacks import ModelCheckpoint, RichProgressBar

from TSVI.data.med_datamodules import Inpaint3DDataModule

from TSVI.models.inpaint_model import Inpaint3DModel
from TSVI.networks.tsvi import create_networks
from TSVI.utils.parse_config import ConfigParser

import torch
import numpy as np
import random



def main(args, config):
    ckpt_callback = ModelCheckpoint(f'ckpts/{args.exp_name}/models', every_n_epochs=config['trainer']['ckpt_epoch'],
                                    save_top_k=-1)
    bar_callback = RichProgressBar(refresh_rate=1)

    save_log_dir = config["env"]["save_log_dir"]
    os.makedirs(save_log_dir, exist_ok=True)

    log_model = False  # no model logging as the model is too large and storage is not enough

    logger = loggers.WandbLogger(
        name=args.exp_name,
        project='tsvi_for_3d_inpainting',
        save_dir=save_log_dir,
        offline=True,
        log_model=log_model)

    tsvi_networks = create_networks(config["model"])
    inpaint_3d_data = Inpaint3DDataModule(config["datamodule"])

    model = Inpaint3DModel(tsvi_networks, config, 'ckpts/' + args.exp_name)
    if model.ema_config["use_ema"]:
        model.reset_ema()

    num_sanity_val_steps = 0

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

    profile_dir = "../tsvi_profile_logs/" + args.exp_name + "/"
    os.makedirs(profile_dir, exist_ok=True)

    txt_dir = "../tsvi_profile_txt/" + args.exp_name + "/"
    os.makedirs(txt_dir, exist_ok=True)

    tb_profile_dir = profile_dir + "tb/"
    os.makedirs(tb_profile_dir, exist_ok=True)

    def chrome_trace_handler(p):
        output = p.key_averages().table(sort_by="self_cpu_time_total", row_limit=50)
        with open(txt_dir + "trace_with_stack" + str(p.step_num) + ".txt", "w") as f:
            f.write(output)
        p.export_chrome_trace(profile_dir + "trace_with_stack_" + str(p.step_num) + ".json")

    tb_trace_handler = torch.profiler.tensorboard_trace_handler(tb_profile_dir)

    handler_type = "tb"
    print("handler_type: ", handler_type)
    if handler_type == "tb":
        trace_handler = tb_trace_handler
    elif handler_type == "chrome":
        trace_handler = chrome_trace_handler
    else:
        raise ValueError("handler_type not recognized")


    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], profile_memory=True, with_stack=True,
                 on_trace_ready=trace_handler) as prof:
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
    np.random.seed(SEED)
    random.seed(SEED)

    args.num_gpus = len(config['env']['gpus'])

    main(args, config)






