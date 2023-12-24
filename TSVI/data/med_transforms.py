from monai import transforms

def get_data_transform_by_name(mode, config):
    """
    :param mode: indicating the mode, train/val/test
    :param config: only the dataset config, data_config["datamodule"]["dataset"]["transforms"] actually
    :return: the monai transform composition
    """
    if mode == "train":
        train_config = config["train"]
        return get_train_transforms_by_name(train_config)
    elif mode == "val":
        val_config = config["val"]
        return get_val_transforms_by_name(val_config)
    elif mode == "test":
        test_config = config["test"]
        return get_test_transforms_by_name(test_config)
    else:
        raise ValueError(f"Only support train/val/test mode now!")

# todo: support more transforms, weak train, weak test, for comparison!
def get_train_transforms_by_name(train_config):
    train_name = train_config["name"]
    args = train_config["args"]
    if train_name == 'strong':
        train_transform = transforms.Compose(
            [
                transforms.LoadImaged(keys=["image", "mask"]),
                transforms.EnsureChannelFirstd(keys=["image", "mask"]),    # todo: check if this is same effect as AddChannel
                transforms.Orientationd(keys=["image", "mask"], axcodes="RAS"),
                transforms.ScaleIntensityRanged(keys=["image"],
                                                a_min=args["ScaleIntensityRanged"]["a_min"],
                                                a_max=args["ScaleIntensityRanged"]["a_max"],
                                                b_min=args["ScaleIntensityRanged"]["b_min"],
                                                b_max=args["ScaleIntensityRanged"]["b_max"],
                                                clip=True),
                transforms.DivisiblePadd(keys=["image", "mask"], k=args["DivisiblePadd"]["k"]),
                transforms.RandFlipd(keys=["image", "mask"],
                                     prob=args["RandFlipd"]["prob"],
                                     spatial_axis=1),
                transforms.RandRotated(keys=["image", "mask"],
                                       prob=args["RandRotated"]["prob"],
                                       range_x=args["RandRotated"]["range_x"],
                                       range_y=args["RandRotated"]["range_y"],
                                       range_z=args["RandRotated"]["range_z"],
                                       mode=["bilinear", "nearest"],
                                       padding_mode=["zeros", "zeros"]),    # the image is rescaled to [0, 1] already
                transforms.RandZoomd(keys=["image", "mask"],
                                     prob=args["RandZoomd"]["prob"],
                                     min_zoom=args["RandZoomd"]["min_zoom"],
                                     max_zoom=args["RandZoomd"]["max_zoom"],
                                     mode=['area', 'nearest']),
                transforms.RandScaleIntensityd(keys="image",
                                               prob=args["RandScaleIntensityd"]["prob"],
                                               factors=args["RandScaleIntensityd"]["factors"]),
                transforms.RandShiftIntensityd(keys="image",
                                               prob=args["RandShiftIntensityd"]["prob"],
                                               offsets=args["RandShiftIntensityd"]["offsets"]),
                transforms.ToTensord(keys=["image", "mask"]),
            ]
        )
    elif train_name == "none":
        train_transform = transforms.Compose(
            [
                transforms.LoadImaged(keys=["image", "mask"]),
                transforms.EnsureChannelFirstd(keys=["image", "mask"]),
                transforms.Orientationd(keys=["image", "mask"], axcodes="RAS"),
                transforms.ScaleIntensityRanged(keys=["image"],
                                                a_min=args["ScaleIntensityRanged"]["a_min"],
                                                a_max=args["ScaleIntensityRanged"]["a_max"],
                                                b_min=args["ScaleIntensityRanged"]["b_min"],
                                                b_max=args["ScaleIntensityRanged"]["b_max"],
                                                clip=True),
                transforms.DivisiblePadd(keys=["image", "mask"], k=args["DivisiblePadd"]["k"]),
                transforms.ToTensord(keys=["image", "mask"]),
            ]
        )
    else:
        raise ValueError(f"Only support strong transforms for training mode now!")
    return train_transform


def get_val_transforms_by_name(val_config):
    val_name = val_config["name"]
    args = val_config["args"]
    if val_name == "none":
        val_transform = transforms.Compose(
            [
                transforms.LoadImaged(keys=["image", "mask"]),
                transforms.AddChanneld(keys=["image", "mask"]),
                transforms.Orientationd(keys=["image", "mask"], axcodes="RAS"),
                transforms.ScaleIntensityRanged(keys=["image"],
                                                a_min=args["ScaleIntensityRanged"]["a_min"],
                                                a_max=args["ScaleIntensityRanged"]["a_max"],
                                                b_min=args["ScaleIntensityRanged"]["b_min"],
                                                b_max=args["ScaleIntensityRanged"]["b_max"],
                                                clip=True),
                transforms.DivisiblePadd(keys=["image", "mask"], k=args["DivisiblePadd"]["k"]),
                transforms.ToTensord(keys=["image", "mask"]),
            ]
        )
    else:
        raise ValueError(f"Only support none transforms for validation mode now!")
    return val_transform

def get_test_transforms_by_name(test_config):
    test_name = test_config["name"]
    args = test_config["args"]
    if test_name == "none":
        test_transform = transforms.Compose(
            [
                transforms.LoadImaged(keys=["image", "mask"]),
                transforms.AddChanneld(keys=["image", "mask"]),
                transforms.Orientationd(keys=["image", "mask"], axcodes="RAS"),
                transforms.ScaleIntensityRanged(keys=["image"],
                                                a_min=args["ScaleIntensityRanged"]["a_min"],
                                                a_max=args["ScaleIntensityRanged"]["a_max"],
                                                b_min=args["ScaleIntensityRanged"]["b_min"],
                                                b_max=args["ScaleIntensityRanged"]["b_max"],
                                                clip=True),
                transforms.DivisiblePadd(keys=["image", "mask"], k=args["DivisiblePadd"]["k"]),
                transforms.ToTensord(keys=["image", "mask"]),
            ]
        )
    else:
        raise ValueError(f"Only support none transforms for validation mode now!")
    return test_transform






