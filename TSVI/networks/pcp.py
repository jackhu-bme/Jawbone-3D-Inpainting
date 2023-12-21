import torch
import torch.nn as nn
import torch.nn.functional as F

from .ade20k import ModelBuilder

IMAGENET_MEAN = torch.FloatTensor([0.485, 0.456, 0.406])[None, :, None, None]
IMAGENET_STD = torch.FloatTensor([0.229, 0.224, 0.225])[None, :, None, None]

class ResNetPL(nn.Module):
    def __init__(self, weight=1, weights_path=None, arch_encoder='resnet50dilated', segmentation=True, choose_slice_ratio=1.0,
                 choose_slice_low_limit=1):
        super().__init__()
        self.impl = ModelBuilder.get_encoder(weights_path=weights_path,
                                             arch_encoder=arch_encoder,
                                             arch_decoder='ppm_deepsup',
                                             fc_dim=2048,
                                             segmentation=segmentation)
        self.impl.eval()
        for w in self.impl.parameters():
            w.requires_grad_(False)

        self.weight = weight

        self.choose_slice_ratio = choose_slice_ratio
        self.choose_slice_low_limit = choose_slice_low_limit

    def forward(self, pred, target):
        # norm from 0~1
        pred, target = torch.clamp(pred, 0, 1), torch.clamp(target, 0, 1)
        pred = (pred - IMAGENET_MEAN.to(pred)) / IMAGENET_STD.to(pred)
        target = (target - IMAGENET_MEAN.to(target)) / IMAGENET_STD.to(target)

        pred_feats = self.impl(pred, return_feature_maps=True)
        target_feats = self.impl(target, return_feature_maps=True)

        result = torch.stack([F.mse_loss(cur_pred, cur_target)
                              for cur_pred, cur_target
                              in zip(pred_feats, target_feats)]).sum() * self.weight
        return result

    @staticmethod
    def gen_permute_params(total_dims, slice_dim,
                           save_dim_num=1):  # the fist dim (batch dim) be saved in the first place
        all_dim_list = list(range(total_dims))  # [0, 1, 2, 3, 4]
        dims_before_list = all_dim_list[save_dim_num: slice_dim]  # [1] for slice_dim = 2
        dims_after_list = all_dim_list[slice_dim + 1:]  # [3, 4] for slice_dim = 2
        new_order = list(range(save_dim_num)) + [slice_dim, ] + dims_before_list + dims_after_list  # [0, 2, 1, 3, 4]
        # return as a tuple
        return tuple(new_order)

    def forward_slices(self, pred_slices, target_slices, slice_dim=None, convert_channels=True, force_ratio=None):
        # shape: (B, C, H, W, D) , suitable for both slice data and the volume data (which is seen as slices from 3 views)
        # slice_dim: the dimension to slice, 2 for H, 3 for W, 4 for D
        # permute the slice dim right after batch dim
        # then reshape to (B * slice_dim, C, h, w)
        # return the outs and mid_feats

        permute_params = self.gen_permute_params(total_dims=5, slice_dim=slice_dim)    # todo: this implementation is ugly, find a better way
        pred_slices = pred_slices.permute(permute_params)
        target_slices = target_slices.permute(permute_params)
        assert pred_slices.shape == target_slices.shape, "the shape of pred_slices and target_slices should be the same"
        B, slice_dim, C, h, w = pred_slices.shape
        pred_slices = pred_slices.reshape(-1, C, h, w)
        target_slices = target_slices.reshape(-1, C, h, w)
        # sample a subset of slices
        ratio = force_ratio if force_ratio is not None else self.choose_slice_ratio
        if ratio < 1.0:
            num_slices = pred_slices.shape[0]
            num_chosen_slices = max(int(num_slices * ratio), self.choose_slice_low_limit)
            chosen_indices = torch.randperm(num_slices)[:num_chosen_slices]
            pred_slices = pred_slices[chosen_indices]
            target_slices = target_slices[chosen_indices]
        assert C == 3 or C == 1, "the channel of pred_slices and target_slices should be 1 or 3"
        if convert_channels:
            if C == 1:
                # convert to 3 channels using repeat
                pred_slices = pred_slices.repeat(1, 3, 1, 1)
                target_slices = target_slices.repeat(1, 3, 1, 1)
        loss = self.forward(pred_slices, target_slices)
        return loss






    def forward_slices_list(self, pred_slices_list, target_slices_list):
        assert len(pred_slices_list) == 3 and len(target_slices_list) == 3, "the length of slices list should be 3, the 3 views of the 3D volume"
        # shape: (B, C, H, W, D)
        total_loss = 0.
        for i, (pred_slices, target_slices) in enumerate(zip(pred_slices_list, target_slices_list)):
            single_view_loss = self.forward_slices(pred_slices, target_slices, slice_dim=i + 2)
            total_loss += single_view_loss
        return total_loss
