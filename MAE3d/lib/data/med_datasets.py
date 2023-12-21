from json import load
import os
import math
import numpy as np

import torch

from torch.utils.data import DataLoader, Dataset

from monai import data
from monai.data import load_decathlon_datalist
from monai.apps import DecathlonDataset, CrossValidation

import warnings

from packaging import version
_persistent_workers = False if version.parse(torch.__version__) < version.parse('1.8.2') else True

idx2label_all = {
    'btcv': ['spleen', 
             'right kidney', 
             'left kidney', 
             'gallbladder', 
             'esophagus', 
             'liver', 
             'stomach',
             'aorta',
             'inferior vena cava',
             'portal vein and splenic vein',
             'pancreas',
             'right adrenal gland',
             'left adrenal gland'],
    'msd_brats': ['TC', 'WT', 'ET']
}

btcv_8cls_idx = [0, 1, 2, 3, 5, 6, 7, 10]

class Sampler(torch.utils.data.Sampler):
    def __init__(self, dataset, num_replicas=None, rank=None,
                 shuffle=True, make_even=True):
        if num_replicas is None:
            if not torch.distributed.is_available():
                raise RuntimeError("Requires distributed package to be available")
            num_replicas = torch.distributed.get_world_size()
        if rank is None:
            if not torch.distributed.is_available():
                raise RuntimeError("Requires distributed package to be available")
            rank = torch.distributed.get_rank()
        self.shuffle = shuffle
        self.make_even = make_even
        self.dataset = dataset
        self.num_replicas = num_replicas
        self.rank = rank
        self.epoch = 0
        self.num_samples = int(math.ceil(len(self.dataset) * 1.0 / self.num_replicas))
        self.total_size = self.num_samples * self.num_replicas
        indices = list(range(len(self.dataset)))
        self.valid_length = len(indices[self.rank:self.total_size:self.num_replicas])

    def __iter__(self):
        if self.shuffle:
            g = torch.Generator()
            g.manual_seed(self.epoch)
            indices = torch.randperm(len(self.dataset), generator=g).tolist()
        else:
            indices = list(range(len(self.dataset)))
        if self.make_even:
            if len(indices) < self.total_size:
                if self.total_size - len(indices) < len(indices):
                    indices += indices[:(self.total_size - len(indices))]
                else:
                    extra_ids = np.random.randint(low=0,high=len(indices), size=self.total_size - len(indices))
                    indices += [indices[ids] for ids in extra_ids]
            assert len(indices) == self.total_size
        indices = indices[self.rank:self.total_size:self.num_replicas]
        self.num_samples = len(indices)
        return iter(indices)

    def __len__(self):
        return self.num_samples

    def set_epoch(self, epoch):
        self.epoch = epoch

def get_json_trainset(args, workers, train_transform=None):
    data_dir = args.data_path
    print(f'=> Get trainset from specified json file {args.json_list}')
    datalist_json = os.path.join(data_dir, args.json_list)

    datalist = load_decathlon_datalist(datalist_json,
                                        True,
                                        "training",
                                        base_dir=data_dir)
    train_ds = data.CacheDataset(
        data=datalist,
        transform=train_transform,
        cache_num=len(datalist),
        cache_rate=1.0,
        num_workers=workers,
    )
    # train_ds = data.Dataset(data=datalist, transform=train_transform)
    return train_ds


def get_mask_set_from_dir(args, mask_transform=None, dict_key="mask", inf_number=1e5):
    mask_dir = args.mask_path
    print(f'=> Get mask set from specified mask dir {mask_dir}')
    mask_list = os.listdir(mask_dir)
    mask_data = [{dict_key: os.path.join(mask_dir, mask)} for mask in mask_list]
    mask_data = mask_data * int(inf_number)  # repeat the mask data for infinite times, avoid the problem of too few mask data
    mask_ds = data.Dataset(data=mask_data, transform=mask_transform)
    return mask_ds


def get_json_valset(args, val_transform=None):
    data_dir = args.data_path
    print(f'=> Get valset from specified json file {args.json_list}')
    datalist_json = os.path.join(data_dir, args.json_list)

    val_files = load_decathlon_datalist(datalist_json,
                                        True,
                                        "validation",
                                        base_dir=data_dir)
    val_ds = data.Dataset(data=val_files, transform=val_transform)
    return val_ds

def get_json_testset(args, test_transform=None):
    data_dir = args.data_path
    print(f'=> Get testset from specified json file {args.json_list}')
    datalist_json = os.path.join(data_dir, args.json_list)

    test_files = load_decathlon_datalist(datalist_json,
                                        True,
                                        "testing",
                                        base_dir=data_dir)
    test_ds = data.Dataset(data=test_files, transform=test_transform)
    return test_ds

# get data loaders
def get_train_loader(args, batch_size, workers, train_transform=None):
    if args.dataset in ['btcv']:
        train_ds = get_json_trainset(args, 
                                     workers=workers, 
                                     train_transform=train_transform)
    else:
        raise NotImplementedError(f"{args.dataset} is not supported yet.")

    train_sampler = Sampler(train_ds) if args.distributed else None
    train_loader = data.DataLoader(train_ds,
                                    batch_size=batch_size,
                                    shuffle=(train_sampler is None),
                                    num_workers=workers,
                                    sampler=train_sampler,
                                    pin_memory=True,
                                    persistent_workers=_persistent_workers)
    return train_loader

def get_val_loader(args, batch_size, workers, val_transform=None):
    if args.dataset in ['btcv']:
        val_ds = get_json_valset(args, val_transform=val_transform)
    else:
        raise NotImplementedError(f"{args.dataset} is not supported yet.")
    val_sampler = Sampler(val_ds, shuffle=False) if args.distributed else None
    val_loader = data.DataLoader(val_ds,
                                 batch_size=batch_size,
                                 shuffle=False,
                                 num_workers=workers,
                                 sampler=val_sampler,
                                 pin_memory=True,
                                 persistent_workers=_persistent_workers)
    return val_loader

def get_mask_loader(args, batch_size, workers, mask_transform=None):
    if args.dataset in ['btcv']:
        mask_ds = get_mask_set_from_dir(args, mask_transform=mask_transform)
    else:
        raise NotImplementedError(f"{args.dataset} is not supported yet.")
    mask_sampler = Sampler(mask_ds, shuffle=False) if args.distributed else None
    mask_loader = data.DataLoader(mask_ds,
                                 batch_size=batch_size,
                                 shuffle=False,
                                 num_workers=workers,
                                 sampler=mask_sampler,
                                 pin_memory=True,
                                 persistent_workers=_persistent_workers)
    return mask_loader

def create_iterator(sample_loader):
    while True:
        for item in sample_loader:
            yield item

def get_mask_iterator(args, batch_size, workers, mask_transform=None):
    mask_loader = get_mask_loader(args, batch_size, workers, mask_transform=mask_transform)
    mask_iterator = create_iterator(mask_loader)
    return mask_iterator



def get_test_loader(args, batch_size, workers, test_transform=None):
    if args.dataset in ['btcv']:
        test_ds = get_json_testset(args, test_transform=test_transform)
    else:
        raise NotImplementedError(f"{args.dataset} is not supported yet.")
    if args.distributed:
        warnings.warn("Distributed test is not supported yet.")
    test_sampler = None
    test_loader = data.DataLoader(test_ds,
                                 batch_size=batch_size,
                                 shuffle=False,
                                 num_workers=workers,
                                 sampler=test_sampler,
                                 pin_memory=True,
                                 persistent_workers=_persistent_workers)
    return test_loader