from json import load
import os
import math
import numpy as np

import torch

from torch.utils.data import DataLoader, Dataset

import random

from monai import data
from monai.transforms import apply_transform

from .med_transforms import get_data_transform_by_name

import json

def read_json(json_file_path):
    with open(json_file_path, "r") as f:
        data = json.load(f)
    return data

def load_data_split(json_file_path, split_name, base_dir):
    json_file = read_json(json_file_path)
    split_list = json_file[split_name]
    new_list_of_dict = []
    for file in split_list:
        new_dict = {"image": os.path.join(base_dir, file["image"]), "mask": os.path.join(base_dir, file["mask"])}
        new_list_of_dict.append(new_dict)
    return new_list_of_dict

class Inpaint3DTrainingDataset(Dataset):
    """
    medical 3D image inpainting dataset;
    created for training mode only, as irregular mask is randomly selected
    for each mode provide optional transforms for data augmentation
    for each mode provide corresponding masks, choose from random select (in 3d mask) or paired image-mask

    Args:
        config: config file, original data_config["datamodule"]["dataset"]
        mode: train, val, test, predict
    """
    def __init__(self, config, mode="train", sampler=None, embedder=None):
        self.config = config
        self.mode = mode
        self.transform = get_data_transform_by_name(mode, config["transforms"])
        self.mask_type = config["mask"]["type"]
        self.paired_data_list = None
        self.segmentation_mask_list = None
        self.segmentation_mask_len = None
        self.get_data_list(config)  # initialize data list, including paired data list and segmentation mask list
        if self.mask_type == "mixed":
            self.paired_ratio = config["mask"]["paired_ratio"]
        self.image_reader = data.NibabelReader()
        # todo: check if this is right or not, think about this considering the AddChannel transform, maybe the channel_dim=1 is needed

        self.sampler = sampler
        self.embedder = embedder

    def __getitem__(self, idx):
        if self.mask_type == "mixed":
            is_paired = random.random() < self.paired_ratio
        elif self.mask_type == "random_select":
            is_paired = False
        elif self.mask_type == "paired":
            is_paired = True
        else:
            raise ValueError(f"Invalid mask type {self.mask_type}")
        if is_paired:
            transformed_batch_data = self.get_paired_item_transformed(idx)
        else:
            image = self.get_image_item(idx)
            mask = self.get_mask_item(idx)
            # mask = mask * 0
            batch_data = {"image": image, "mask": mask}

            # todo: check after using dataloader, whether the image_shape will be changed into list of batch data info
            transformed_batch_data = apply_transform(self.transform, batch_data)
        # sample the needed data and embed the coordinates
        image_shape = transformed_batch_data["image"].shape
        batch_sampler_dict = self.sampler.sample_image(image_shape)    # this is conducted in the image-level, not the batch-level
        # this is conducted in the image-level, not the batch-level, and the default device is cpu, with buffer mechanism
        sampled_coord_embedding = self.embedder.embed_image(image_shape, batch_sampler_dict)
        # conduct sampling and embedding on images and masks
        sampled_image_list = self.sampler.sample_image_by_dict(transformed_batch_data["image"], batch_sampler_dict)
        # this mask sampling process contain no interpolation, so the mask will be sampled in the same way as the image
        sampled_mask_list = self.sampler.sample_image_by_dict(transformed_batch_data["mask"] * 0, batch_sampler_dict)
        # the sampler_obj can not be used in the dataloader, so it should be removed, but this will be passed to the model later by parameter passing
        image_sampler_dict = batch_sampler_dict.copy()
        image_sampler_dict = self.sampler.pack_sampler_dict(image_sampler_dict)
        transformed_batch_data["sampler_dict"] = image_sampler_dict
        transformed_batch_data["sampled_image_list"] = sampled_image_list
        transformed_batch_data["sampled_mask_list"] = sampled_mask_list
        transformed_batch_data["sampled_coord_embeddings"] = sampled_coord_embedding
        return transformed_batch_data


    def __len__(self):
        return len(self.paired_data_list)

    def get_paired_item_transformed(self, idx):
        batch_item = self.paired_data_list[idx]
        transformed_item = apply_transform(self.transform, batch_item)  # data augmentation
        return transformed_item

    def get_image_item(self, idx):
        image_path = self.paired_data_list[idx]["image"]
        # # load image data (.nii.gz) by monai
        # image = self.image_reader.read(image_path)
        return image_path

    def get_mask_item(self, idx):
        """
        only get mask from segmentation mask list
        :param idx:
        :return:
        """
        rand_idx = random.randint(0, self.segmentation_mask_len - 1)
        mask_path = self.segmentation_mask_list[rand_idx]
        # mask = self.image_reader.read(mask_path)
        return mask_path


    def get_data_list(self, config):
        # get image list
        # get optional chosen mask list
        paired_data_json_path = os.path.join(config["data_path"], config["paired_json_list"])
        mode_name = config["mode_name"][self.mode]
        self.paired_data_list = load_data_split(paired_data_json_path, split_name=mode_name,
                                                        base_dir=config["data_path"])
        if self.mask_type == "random_select" or self.mask_type == "mixed":
            # get random select mask list
            segmentation_mask_json_path = os.path.join(config["data_path"], config["mask"]["segmentation_mask_json"])
            segmentation_mask_dict = read_json(segmentation_mask_json_path)
            self.segmentation_mask_list = [item["mask"] for item in segmentation_mask_dict] # ratio is not used here
            self.segmentation_mask_len = len(self.segmentation_mask_list)


def get_non_train_dataset(config, mode):
    paired_data_json_path = os.path.join(config["data_path"], config["paired_json_list"])
    if mode in ["val", "test", "predict"]:
        try:
            mode_name = config["mode_name"][mode]
        except Exception as e:
            raise ValueError(f"Invalid mode {mode} for dataset.")
        paired_data_list = load_data_split(paired_data_json_path, split_name=mode_name,
                                                        base_dir=config["data_path"])
        # data demo format: [{'image': 'image_dir/1.nii.gz', 'mask': 'mask_dir/1.nii.gz'},
        # {'image': 'image_dir/2.nii.gz', 'mask': 'mask_dir/2.nii.gz'}]
        transform = get_data_transform_by_name(mode, config["transforms"])
        return data.Dataset(data=paired_data_list, transform=transform)
    else:
        raise ValueError(f"Invalid mode {mode} for non_train dataset.")


if __name__ == "__main__":
    # unit test
    import yaml
    data_config_rel_path = "./configs/teeth_data_config.yaml"
    data_config = yaml.load(open(data_config_rel_path, "r"), Loader=yaml.FullLoader)
    # print(data_config)
    dataset_config = data_config["datamodule"]["dataset"]
    print(dataset_config)
    demo_train_dataset = Inpaint3DTrainingDataset(dataset_config, mode="train")

