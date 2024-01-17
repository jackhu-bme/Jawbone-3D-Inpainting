import torch
import torch.nn as nn
import torch.nn.functional as F


from .ade20k import ModelBuilder

IMAGENET_MEAN = torch.FloatTensor([0.485, 0.456, 0.406])[None, :, None, None]
IMAGENET_STD = torch.FloatTensor([0.229, 0.224, 0.225])[None, :, None, None]

class ResNetPL(nn.Module):
    def __init__(self, weight=1, weights_path=None, arch_encoder='resnet50dilated', segmentation=True, choose_slice_ratio=1.0,
                 choose_slice_low_limit=1, combine=False, combine_infer_shape=(256, 256), test_batch_size=None):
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

        self.combine = combine
        self.combine_infer_shape = combine_infer_shape

        self.test_batch_size = test_batch_size

    def forward(self, pred, target, cal_metrics=False):
        # norm from 0~1
        pred, target = torch.clamp(pred, 0, 1), torch.clamp(target, 0, 1)
        pred = (pred - IMAGENET_MEAN.to(pred)) / IMAGENET_STD.to(pred)
        target = (target - IMAGENET_MEAN.to(target)) / IMAGENET_STD.to(target)

        pred_feats = self.impl(pred, return_feature_maps=True)
        target_feats = self.impl(target, return_feature_maps=True)

        result = torch.stack([F.mse_loss(cur_pred, cur_target)
                              for cur_pred, cur_target
                              in zip(pred_feats, target_feats)]).sum()
        if not cal_metrics:
            result *= self.weight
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


    def permute_slices(self, slices, total_dims=5, slice_dim=None):
        # permute the slice dim right after batch dim
        # then reshape to (B * slice_dim, C, h, w)
        permute_params = self.gen_permute_params(total_dims=total_dims,
                                                 slice_dim=slice_dim)  # todo: this implementation is ugly, find a better way
        slices = slices.permute(permute_params)
        B, n_slices, C, h, w = slices.shape
        slices = slices.reshape(B * n_slices, C, h, w)
        return slices

    def forward_slices(self, pred_slices, target_slices, convert_channels=True, force_ratio=None, iterative=False, cal_metrics=False):
        # shape: (B, C, H, W, D) , suitable for both slice data and the volume data (which is seen as slices from 3 views)
        # slice_dim: the dimension to slice, 2 for H, 3 for W, 4 for D
        # return the outs and mid_feats
        assert pred_slices.shape == target_slices.shape, "the shape of pred_slices and target_slices should be the same"
        _, C, h, w = pred_slices.shape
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
        if not iterative:
            loss = self.forward(pred_slices, target_slices, cal_metrics=cal_metrics)
        else:
            batch_size = self.test_batch_size
            # split into batches and forward one by one
            num_slices = pred_slices.shape[0]
            num_batches = num_slices // batch_size
            if num_slices % batch_size != 0:
                num_batches += 1
            loss = 0.
            for i in range(num_batches):
                pred_slices_batch = pred_slices[i * batch_size: (i + 1) * batch_size]
                target_slices_batch = target_slices[i * batch_size: (i + 1) * batch_size]
                loss += self.forward(pred_slices_batch, target_slices_batch, cal_metrics=cal_metrics) * pred_slices_batch.shape[0]
            loss /= num_batches
        return loss



    def forward_slices_list(self, pred_slices_list, target_slices_list, actual_slices=False):
        assert len(pred_slices_list) == 3 and len(target_slices_list) == 3, "the length of slices list should be 3, the 3 views of the 3D volume"
        # shape: (B, C, H, W, D)
        total_loss = 0.
        if self.combine:
            pred_slices_combined, target_slices_combined = [], []
            for i, (pred_slices, target_slices) in enumerate(zip(pred_slices_list, target_slices_list)):
                pred_slices = self.permute_slices(pred_slices, slice_dim=i + 2)
                if actual_slices:
                    pred_slices = F.interpolate(pred_slices, size=self.combine_infer_shape, mode="bilinear")
                target_slices = self.permute_slices(target_slices, slice_dim=i + 2)
                if actual_slices:
                    target_slices = F.interpolate(target_slices, size=self.combine_infer_shape, mode="bilinear")
                pred_slices_combined.append(pred_slices)
                target_slices_combined.append(target_slices)
            # concat all the slices in dim 0
            pred_slices_combined = torch.cat(pred_slices_combined, dim=0)
            target_slices_combined = torch.cat(target_slices_combined, dim=0)
            # forward
            total_loss = self.forward_slices(pred_slices_combined, target_slices_combined)
        else:
            for i, (pred_slices, target_slices) in enumerate(zip(pred_slices_list, target_slices_list)):
                pred_slices = self.permute_slices(pred_slices, slice_dim=i + 2)
                target_slices = self.permute_slices(target_slices, slice_dim=i + 2)
                single_view_loss = self.forward_slices(pred_slices, target_slices)
                total_loss += single_view_loss / 3.
        return total_loss
