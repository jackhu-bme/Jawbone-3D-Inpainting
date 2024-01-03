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

    tsvi_networks = create_networks(config["model"])
    inpaint_3d_data = Inpaint3DDataModule(config["datamodule"])

    inpaint_3d_data.setup("fit")

    model = Inpaint3DModel(tsvi_networks, config, 'ckpts/' + args.exp_name)

    model.to("cuda:0")

    profile_dir = "./profile_logs/" + args.exp_name + "/"
    os.makedirs(profile_dir, exist_ok=True)

    txt_dir = "./profile_txt/" + args.exp_name + "/"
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

    data_batch = next(iter(inpaint_3d_data.train_dataloader()))
    data_batch["image"] = data_batch["image"].to("cuda:0")
    data_batch["mask"] = data_batch["mask"].to("cuda:0")


    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], profile_memory=True,
                 schedule=torch.profiler.schedule(wait=1, warmup=1, active=3), with_stack=True,
                 on_trace_ready=trace_handler) as prof:
        # with record_function("profile_training_step"):
        for i in range(5):
            # print(len(inpaint_3d_data.train_dataloader()))
            model.profile_training_step(data_batch, i)
            prof.step()
    # model.profile_training_step(data_batch, 0)


    # prof.export_chrome_trace(profile_dir + "/trace_training_no_sample_tmp.json")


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






