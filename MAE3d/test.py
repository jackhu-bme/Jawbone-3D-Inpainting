# this test script has two functions:
# 1. test the model on the test set
# 2. as a demo for the tsvi model, test the 3d masks and 3d images on mae3d model


import os
import warnings

import torch
import torch.multiprocessing as mp
# torch.multiprocessing.set_sharing_strategy('file_system')
import wandb

import sys
sys.path.append('lib/')

from lib.utils import get_conf
import lib.trainers as trainers




def main():

    args = get_conf()
    main_worker(args)


def main_worker(args):
    # todo: set the device by args.gpu

    # init trainer
    trainer_class = getattr(trainers, f'{args.trainer_name}', None)
    assert trainer_class is not None, f"Trainer class {args.trainer_name} is not defined"
    trainer = trainer_class(args)


    # create model
    trainer.build_model()
    if args.checkpoint:
        trainer.load_ckpt()
    trainer.build_single_test_dataloader()

    for batch_data in trainer.test_dataloader:
        image = batch_data['image']
        mask = batch_data['label']
        # todo: solve the save_name by providing the image name from filename_or_obj attribute from metatensor
        save_name = image.meta["filename_or_obj"][0].split('/')[-1]
        trainer.test_single_data(image, mask, save_name=save_name)
        break


if __name__ == '__main__':
    main()
