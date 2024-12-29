from typing import Iterator

import torch.nn as nn
import torch.nn.functional as F
import torch

import numpy as np

from .ffc3d import NLayerFFCResNet

from .sampler import get_rescaled_coords_by_shape

from .modules import ResBlock, DownBlock, UpBlock, SN_Conv3d

# Conv support use or not spectral norm
class Conv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, transpose=False,
                 use_spectral_norm=False):
        super(Conv, self).__init__()
        self.out_channels = out_channels
        if transpose:
            self.conv = nn.ConvTranspose3d(in_channels, out_channels,
                                           kernel_size=kernel_size, stride=stride,
                                           padding=padding, bias=not use_spectral_norm)
        else:
            self.conv = nn.Conv3d(in_channels, out_channels,
                                  kernel_size=kernel_size, stride=stride,
                                  padding=padding, bias=not use_spectral_norm)
        if use_spectral_norm:
            self.conv = spectral_norm(self.conv)

    def forward(self, x):
        return self.conv(x)

def spectral_norm(module, mode=True):
    if mode:
        return nn.utils.spectral_norm(module)
    return module


class GateConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, transpose=False):
        super(GateConv, self).__init__()
        self.out_channels = out_channels
        if transpose:
            self.gate_conv = nn.ConvTranspose3d(in_channels, out_channels * 2,
                                                kernel_size=kernel_size,
                                                stride=stride, padding=padding)
        else:
            self.gate_conv = nn.Conv3d(in_channels, out_channels * 2,
                                       kernel_size=kernel_size,
                                       stride=stride, padding=padding)

    def forward(self, x):
        x = self.gate_conv(x)
        (x, g) = torch.split(x, self.out_channels, dim=1)
        return x * torch.sigmoid(g)



class ConvDownSample(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.use_spectral_norm = (config["norm_type"] in ["SpectralNorm3D", "BN+SN", "IN+SN"])
        self.blocks = self.create_blocks(config)


    def create_blocks(self, config):
        blocks = []
        # first layer
        in_channels = config["in_channels"]
        out_channels = int(config["out_channels_final"] / (2 ** (config["num_blocks"] - 1)))
        block = nn.Sequential(
            SN_Conv3d(in_channels, out_channels, 3, padding=1),
            # nn.ReflectionPad3d(3),
            # Conv(in_channels=in_channels, out_channels=out_channels, kernel_size=7, stride=2, padding=0, use_spectral_norm=self.use_spectral_norm),
            # # currently using kernel_size=7 (padding=3), if need to consume less GPU memory, can change to kernel_size=5  (padding=2) / 3 (padding=1)
            # # when using kernel size=7 might be too huge for the first layer, so need to tune this in the future
            # # when batch_size=4, this consumes 23G(peak) 8G(final) GPU memory for this layer simple (precision of torch: float32)
            # # only this layer cost
            # # test scale: teeth data, (480, 320, 320)
            # self.create_norm_layer(config["norm_type"], out_channels),
            # # nn.ReLU(True)
            # nn.LeakyReLU(0.2, True),
            ResBlock(out_channels, out_channels, use_spectral_norm=self.use_spectral_norm)
        )
        blocks.append(block)
        # other layers
        for i in range(config["num_blocks"] - 1):
            in_channels = out_channels # same as the last layer
            out_channels = in_channels * 2
            block = nn.Sequential(
                DownBlock(in_channels, in_channels, use_spectral_norm=self.use_spectral_norm),
                # Conv(in_channels=in_channels, out_channels=out_channels, kernel_size=3, stride=2, padding=1, use_spectral_norm=self.use_spectral_norm),
                # self.create_norm_layer(config["norm_type"], out_channels),
                # nn.LeakyReLU(0.2, True),
                ResBlock(in_channels, out_channels, use_spectral_norm=self.use_spectral_norm)
            )
            blocks.append(block)
        return nn.Sequential(*blocks)

    @staticmethod
    def create_norm_layer(norm_type, out_channels):
        if norm_type == "BatchNorm3D":
            return nn.BatchNorm3d(out_channels)
        elif norm_type == "SpectralNorm3D":
            return nn.Identity() # this will enable the spectral norm in the Conv class, here just need to add Identity
        elif norm_type == "InstanceNorm3D":
            return nn.InstanceNorm3d(out_channels, eps=1e-6, affine=False)
        elif norm_type == "BN+SN":
            return nn.BatchNorm3d(out_channels)
        elif norm_type == "IN+SN":
            return nn.InstanceNorm3d(out_channels, eps=1e-6, affine=False)
        else:
            raise NotImplementedError

    def forward(self, x, *args, **kwargs):
        return self.blocks(x)

    def forward_multi_features(self, x, *args, **kwargs):
        feature_maps = []
        for block in self.blocks:
            x = block(x)
            feature_maps.append(x)
        return feature_maps # only return the feature maps, not the final output


class ConvDownSampleWithMAE(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.aggregate_start_ind = config["downsample"]["num_blocks"] - config["mae_upsample"]["num_blocks"]
        self.downsample_blocks = self.create_downsample_blocks(config["downsample"])
        self.mae_upsample_n = np.log2(config["mae_upsample"]["mae_init_scale_factor"]).astype(np.int32)
        self.mae_upsample_blocks = self.create_mae_upsample_blocks(config["mae_upsample"])
        assert config["downsample"]["out_channels_final"] == config["mae_upsample"]["middle_channels"]
        self.weight_parameters = nn.Parameter(torch.zeros((config["mae_upsample"]["num_blocks"],), dtype=torch.float32), requires_grad=True)

    def create_mae_upsample_blocks(self, config):
        blocks = []
        # init layers of upsampling the mae feats, only the scale, not changing the channels
        for j in range(self.mae_upsample_n):
            block = nn.Sequential(
                Conv(in_channels=config["in_channels"], out_channels=config["middle_channels"], kernel_size=4, stride=2, padding=1, transpose=True, use_spectral_norm=(config["norm_type"] == "SpectralNorm3D")),
                self.create_norm_layer(config["norm_type"], config["middle_channels"]),
                nn.ReLU(True)
            )
            blocks.append(block)
        # first layer
        in_channels = config["middle_channels"]
        out_channels = in_channels // 2
        for i in range(config["num_blocks"]):
            if config["conv_type"] == "Conv3D":
                block = nn.Sequential(
                    Conv(in_channels=in_channels, out_channels=out_channels, kernel_size=4, stride=2, padding=1, transpose=True, use_spectral_norm=(config["norm_type"] == "SpectralNorm3D")),
                    self.create_norm_layer(config["norm_type"], out_channels),
                    nn.ReLU(True)
                )
            elif config["conv_type"] == "GateConv3D":
                block = nn.Sequential(
                    GateConv(in_channels=in_channels, out_channels=out_channels, kernel_size=4, stride=2, padding=1, transpose=True),   # only support BN with GatedConv now
                    self.create_norm_layer(config["norm_type"], out_channels),
                    nn.ReLU(True)
                )
            else:
                raise NotImplementedError
            blocks.append(block)
            in_channels = out_channels
            out_channels = in_channels // 2
        return nn.Sequential(*blocks)

    def create_downsample_blocks(self, config):
        blocks = []
        # first layer
        out_channels = int(config["out_channels_final"] / (2 ** (config["num_blocks"] - 1)))
        block = nn.Sequential(
            nn.ReflectionPad3d(3),
            Conv(in_channels=config["in_channels"], out_channels=out_channels, kernel_size=7, stride=2, padding=0, use_spectral_norm=(config["norm_type"] == "SpectralNorm3D")),
            # currently using kernel_size=7 (padding=3), if you need to consume less GPU memory, can change to kernel_size=5  (padding=2) / 3 (padding=1)
            # when using kernel size=7 might be too huge for the first layer, so need to tune this in the future
            # when batch_size=4, this consumes 23G(peak) 8G(final) GPU memory for this layer simple (precision of torch: float32)
            # only this layer cost
            # test scale: teeth data, (480, 320, 320)
            self.create_norm_layer(config["norm_type"], out_channels),
            nn.LeakyReLU(0.2, True)
        )
        blocks.append(block)
        # other layers
        for i in range(config["num_blocks"] - 1):
            in_channels = out_channels # same as the last layer
            out_channels = in_channels * 2
            block = nn.Sequential(
                Conv(in_channels=in_channels, out_channels=out_channels, kernel_size=3, stride=2, padding=1, use_spectral_norm=(config["norm_type"] == "SpectralNorm3D")),
                self.create_norm_layer(config["norm_type"], out_channels),
                nn.LeakyReLU(0.2, True)
            )
            blocks.append(block)
        return nn.Sequential(*blocks)

    @staticmethod
    def create_norm_layer(norm_type, out_channels):
        if norm_type in ["BatchNorm3D", "BN+SN"]:
            return nn.BatchNorm3d(out_channels)
        elif norm_type == "SpectralNorm3D":
            return nn.Identity() # this will enable the spectral norm in the Conv class, here just need to add Identity
        elif norm_type in ["InstanceNorm3D", "IN+SN"]:
            return nn.InstanceNorm3d(out_channels, eps=1e-6, affine=False)
        else:
            raise NotImplementedError

    def forward(self, x, mae_feats, *args, **kwargs):
        # generate the upsample feats from mae_feats
        mae_upsample_feats = [mae_feats, ]
        tmp_feats = mae_feats
        for i, block in enumerate(self.mae_upsample_blocks):
            tmp_feats = block(tmp_feats)
            if i >= self.mae_upsample_n:
                mae_upsample_feats.append(tmp_feats * self.weight_parameters[i - self.mae_upsample_n])
        mae_upsample_feats.reverse()    # reverse the order to match the downsample feats
        for j, block in enumerate(self.downsample_blocks):
            if j >= self.aggregate_start_ind:
                x = x + mae_upsample_feats[j - self.aggregate_start_ind]
            x = block(x)
        return x

    def forward_multi_features(self, x, mae_feats, *args, **kwargs):
        feature_maps = []
        # generate the upsample feats from mae_feats
        mae_upsample_feats = [mae_feats, ]
        tmp_feats = mae_feats
        for i, block in enumerate(self.mae_upsample_blocks):
            tmp_feats = block(tmp_feats)
            if i >= self.mae_upsample_n:
                mae_upsample_feats.append(tmp_feats * self.weight_parameters[i - self.mae_upsample_n])
        mae_upsample_feats.reverse()  # reverse the order to match the downsample feats
        for j, block in enumerate(self.downsample_blocks):
            if j >= self.aggregate_start_ind:
                x = x + mae_upsample_feats[j - self.aggregate_start_ind]
            x = block(x)
            feature_maps.append(x)
        return feature_maps # only return the feature maps, not the final output


class FeatureProcessor(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.feature_aggregation_type = config["FeatureAggregation"]
        self.point_aggregation_type = config["PointAggregation"]
        self.concat_coord_embedding = config.get("concat_coord_embedding", True)
        if self.point_aggregation_type == "lte":
            lte_bias_list = [[-1, -1, -1], [-1, -1, 1], [-1, 1, -1], [-1, 1, 1], [1, -1, -1], [1, -1, 1], [1, 1, -1], [1, 1, 1]]
            self.lte_bias_list = [torch.tensor(bias, dtype=torch.float32) for bias in lte_bias_list]
            self.unfold_config = config["unfold"]
            if self.unfold_config["use_unfold"]:
                self.unfold_A = self.create_unfold(self.unfold_config)
                self.unfold_f = self.create_unfold(self.unfold_config)
                # todo: implement the unfold layer for 3d tensor in the future
            else:
                self.unfold_A, self.unfold_f = None, None
            from .mlp import LteMLP
            self.mlp_low, self.mlp_high = LteMLP(config["mlp"]), LteMLP(config["mlp"])
        elif self.point_aggregation_type == "liif":
            self.unfold = self.create_unfold(config["unfold"])
            lte_bias_list = [[-1, -1, -1], [-1, -1, 1], [-1, 1, -1], [-1, 1, 1], [1, -1, -1], [1, -1, 1], [1, 1, -1],
                             [1, 1, 1]]
            self.lte_bias_list = [torch.tensor(bias, dtype=torch.float32) for bias in lte_bias_list]
            liif_bias_list = [[0, 0, 0]]
            self.liif_bias_list = [torch.tensor(bias, dtype=torch.float32) for bias in liif_bias_list]
            # todo: check the mlp config and implement the mlp
            from .mlp import LiifMLP
            self.mlp_low, self.mlp_high = LiifMLP(config["mlp_low"]), LiifMLP(config["mlp_high"])
            self.high_weight = nn.Parameter(torch.zeros(1, dtype=torch.float32), requires_grad=True)
        else:
            self.lte_bias_list = None
            self.mlp = None

    @staticmethod
    def create_unfold(unfold_config):
        unfold_modules = [nn.Conv3d(in_channels=unfold_config["in_channels"],
                                    out_channels=unfold_config["out_channels"],
                                    kernel_size=(3, 3, 3), padding=1, stride=1)]
        if unfold_config.get("norm", False):
            if unfold_config["norm_type"] == "BN":
                unfold_modules.append(nn.BatchNorm3d(unfold_config["out_channels"]))
                # the unfold function is applied to the mae_feats, which is a 3d tensor (shape: B, C, H, W, D)
            else:
                raise NotImplementedError
        if unfold_config.get("activation", False):
            if unfold_config["activation_type"] == "ReLU":
                unfold_modules.append(nn.ReLU(True))
            elif unfold_config["activation_type"] == "LeakyReLU":
                unfold_modules.append(nn.LeakyReLU(0.2, True))
            else:
                raise NotImplementedError
        return nn.Sequential(*unfold_modules)

    def forward(self, mae_feats, encoded_feats, sampled_coord_embedding, sampler_dict, **kwargs):
        """
        process features for a single batch
        scale factor is 32 (r)
        :param mae_feats: shape: H/r, W/r, D/r (B, C is left out)
        :param encoded_feats: [(H/r1, W/r1, D/r1), (H/r2, W/r2, D/r2), ... (H/rn, W/rn, D/rn)], (r1=2, rn=r) (B, C is left out)
        :param sampled_coord_embedding: shape: H/r, W/r, D/r, 3*num_fns todo: check this description after the embedder class is finished
        :param sampler_dict: to specify the type and range to sample, only generate the features of sampled points from sampled patch/slices
        :return:
        """
        image_shape = sampler_dict["image_shape"]
        sampler = sampler_dict["sampler_obj"]
        use_mae_intensities = "mae_intensities" in kwargs.keys() and "use_mae_intensities" in kwargs.keys() and kwargs["use_mae_intensities"]
        # image-level sampling
        if use_mae_intensities:
            mae_intensities = kwargs["mae_intensities"]
            sampled_mae_intensities = sampler.sample_by_dict(mae_intensities, sampler_dict)
        else:
            sampled_mae_intensities = None
        # feature-level sampling and interpolation (outs are image-level features)
        if self.point_aggregation_type == "Interpolation":
            # aggregated_mae_feats_multi_views = sampler.interpolate_sampled_feats(mae_feats, size=image_shape,
            #                                                                      sampler_dict=sampler_dict)
            # aggregated_encoded_feats_multi_views = [
            #     sampler.interpolate_sampled_feats(encoded_feat, size=image_shape, sampler_dict=sampler_dict) for
            #     encoded_feat in encoded_feats]
            if sampler_dict["type"] == "Patch3DSampler" and mae_feats.shape[2:] == image_shape:
                # directly use the mae_feats as the aggregated features
                aggregated_mae_feats_multi_views = [mae_feats, ] * 3
                aggregated_encoded_feats_multi_views = [encoded_feat for encoded_feat in encoded_feats]
                # just to debug in v7 exp
            else:
                # interpolate the encoded features to the same shape as the before down-sampled features
                aggregated_mae_feats_multi_views = sampler.interpolate_sampled_feats(mae_feats, size=image_shape, sampler_dict=sampler_dict)
                aggregated_encoded_feats_multi_views = [sampler.interpolate_sampled_feats(encoded_feat, size=image_shape, sampler_dict=sampler_dict) for encoded_feat in encoded_feats]
        elif self.point_aggregation_type == "Nearest":
            aggregated_mae_feats_multi_views = sampler.interpolate_sampled_feats(mae_feats, size=image_shape,
                                                                                 sampler_dict=sampler_dict, nearest=True)
            aggregated_encoded_feats_multi_views = [
                sampler.interpolate_sampled_feats(encoded_feat, size=image_shape, sampler_dict=sampler_dict, nearest=True) for
                encoded_feat in encoded_feats]
        elif self.point_aggregation_type == "liif":
            B, C, H, W, D = mae_feats.shape
            feat_shape_tuple = (H, W, D, B)
            unfold_feats = self.unfold(mae_feats).view(B, -1, H, W, D)
            shape_tensor = torch.tensor([D, W, H],
                                        dtype=torch.float32)  # as the coordinates is in the order of (z, y, x)
            feat_point_center_coords = get_rescaled_coords_by_shape(feat_shape_tuple, device=mae_feats.device)
            # sampled_feats_list = []
            aggregated_mae_feats_multi_views = sampler.interpolate_sampled_feats(mae_feats, size=image_shape,
                                                                                 sampler_dict=sampler_dict,
                                                                                 nearest=False, padding_mode="border")
            sampled_delta_list = []
            areas_list = []
            cell_bias_list = [bias / shape_tensor for bias in self.lte_bias_list]
            for bias in cell_bias_list:
                # sample the eight nearest feature points
                # sampled_feats_list.append(sampled_nearst_feats)
                # sample the coordinates of eight nearest feature points
                sampled_feat_center_coords = sampler.interpolate_sampled_feats(feat_point_center_coords,
                                                                               size=image_shape,
                                                                               sampler_dict=sampler_dict, bias=bias,
                                                                               nearest=True, padding_mode="zeros",
                                                                               clamp=True)
                # use the sampled coordinates - feat_point_center_coords to get the coord delta
                # the first 3 channels are the coordinates
                sampled_coords = [sampled_single_coord_embedding[:, :3].flip(dims=[1, ]) for
                                  sampled_single_coord_embedding in sampled_coord_embedding]
                shape_tensor_broad = shape_tensor.view(1, 3, 1, 1, 1).to(sampled_coords[0].device) / 2
                sampled_delta_coords = [(sampled_single_coord - sampled_feat_center_coord) * shape_tensor_broad for
                                        sampled_single_coord, sampled_feat_center_coord in
                                        zip(sampled_coords, sampled_feat_center_coords)]
                # * shape_tensor for normalization, and the final area (volume) sum is 1
                sampled_delta_list.append(sampled_delta_coords)
                areas = [torch.abs(sampled_delta[:, 0] * sampled_delta[:, 1] * sampled_delta[:, 2]) for sampled_delta in
                         sampled_delta_coords]
                areas_list.append(areas)
            area_sum_list = [[]] * len(areas_list[0])
            middle_bias_list = [bias / shape_tensor for bias in self.liif_bias_list]
            sampled_middle_delta_list = []
            for bias in middle_bias_list:
                sampled_feat_center_coords = sampler.interpolate_sampled_feats(feat_point_center_coords,
                                                                               size=image_shape,
                                                                               sampler_dict=sampler_dict, bias=bias,
                                                                               nearest=True, padding_mode="zeros",
                                                                               clamp=True)
                # use the sampled coordinates - feat_point_center_coords to get the coord delta
                # the first 3 channels are the coordinates
                sampled_coords = [sampled_single_coord_embedding[:, :3].flip(dims=[1, ]) for
                                  sampled_single_coord_embedding in sampled_coord_embedding]
                shape_tensor_broad = shape_tensor.view(1, 3, 1, 1, 1).to(sampled_coords[0].device) / 2
                sampled_delta_coords = [(sampled_single_coord - sampled_feat_center_coord) * shape_tensor_broad for
                                        sampled_single_coord, sampled_feat_center_coord in
                                        zip(sampled_coords, sampled_feat_center_coords)]
                # * shape_tensor for normalization, and the final area (volume) sum is 1
                sampled_middle_delta_list.append(sampled_delta_coords)
            for i in range(len(areas_list[0])):
                area_sum_list[i] = torch.zeros_like(areas_list[0][i])
                for j in range(len(areas_list)):
                    area_sum_list[i] += areas_list[j][i]
            areas_list.reverse()
            weighted_out_list = self.forward_single_liif_high(cell_bias_list, sampler, sampler_dict, unfold_feats,
                                                             image_shape, sampled_delta_list,
                                                             areas_list, area_sum_list)
            # trilinear interpolation to get the interpolated features for liif mlp
            # direct return the results as tuples, and this will be decoupled in the liif mlp

            # reorganize the weighted out list and sum
            sum_out_list = [sum(weighted_outs) for weighted_outs in zip(*weighted_out_list)]
            final_out_list = []
            # sum_out_list = [0, ] * 3  # only for debug the low freq only forwarding
            for mae_feats, sampled_delta, sum_out in zip(aggregated_mae_feats_multi_views, sampled_middle_delta_list[0], sum_out_list):
                final_out = sum_out * self.high_weight + self.mlp_low.forward_low_freq_simple(mae_feats, sampled_delta=sampled_delta)
                final_out_list.append(final_out)
                # del mae_feats, low_freq, final_out
                # torch.cuda.empty_cache()
            return final_out_list
        elif self.point_aggregation_type == "lte":
            # follow the lte paper, and concat the features of eight nearest feature points, with corresponding delta as additional features
            # when forwarding, split and forward for eight times, and then weighted add
            # the weighted add is implemented in the forward function, and the weight is the area of the corresponding triangle
            # only use the aggregated mae feats for each view
            # unfold the mae_feats before sampling
            B, C, H, W, D = mae_feats.shape
            unfold_feats_A = self.unfold_A(mae_feats).view(B, -1 , H, W, D) # this version use mae_feats for low branch, and use the unfolded mae_feats for high branch
            unfold_feats_f = self.unfold_f(mae_feats).view(B, -1 , H, W, D)
            feat_shape_tuple = (H, W, D, B)
            shape_tensor = torch.tensor([D, W, H], dtype=torch.float32) # as the coordinates is in the order of (z, y, x)
            feat_point_center_coords = get_rescaled_coords_by_shape(feat_shape_tuple, device=mae_feats.device)
            # sampled_feats_list = []
            aggregated_mae_feats_multi_views = sampler.interpolate_sampled_feats(mae_feats, size=image_shape,
                                                                                 sampler_dict=sampler_dict,
                                                                                 nearest=False, padding_mode="border")
            sampled_delta_list = []
            areas_list = []
            cell_bias_list = [bias / shape_tensor for bias in self.lte_bias_list]
            for bias in cell_bias_list:
                # sample the eight nearest feature points
                # sampled_feats_list.append(sampled_nearst_feats)
                # sample the coordinates of eight nearest feature points
                sampled_feat_center_coords = sampler.interpolate_sampled_feats(feat_point_center_coords, size=image_shape, sampler_dict=sampler_dict, bias=bias, nearest=True, padding_mode="zeros", clamp=True)
                # use the sampled coordinates - feat_point_center_coords to get the coord delta
                # the first 3 channels are the coordinates
                sampled_coords = [sampled_single_coord_embedding[:, :3].flip(dims=[1,]) for sampled_single_coord_embedding in sampled_coord_embedding]
                shape_tensor_broad = shape_tensor.view(1, 3, 1, 1, 1).to(sampled_coords[0].device) / 2
                sampled_delta_coords = [(sampled_single_coord - sampled_feat_center_coord) * shape_tensor_broad for sampled_single_coord, sampled_feat_center_coord in zip(sampled_coords, sampled_feat_center_coords)]
                # * shape_tensor for normalization, and the final area (volume) sum is 1
                sampled_delta_list.append(sampled_delta_coords)
                areas = [torch.abs(sampled_delta[:, 0] * sampled_delta[:, 1] * sampled_delta[:, 2]) for sampled_delta in sampled_delta_coords]
                areas_list.append(areas)
            area_sum_list = [[]] * len(areas_list[0])
            for i in range(len(areas_list[0])):
                area_sum_list[i] = torch.zeros_like(areas_list[0][i])
                for j in range(len(areas_list)):
                    area_sum_list[i] += areas_list[j][i]
            areas_list.reverse()
            weighted_out_list = self.forward_single_lte_high(cell_bias_list, sampler, sampler_dict, unfold_feats_A, unfold_feats_f, image_shape, sampled_delta_list, areas_list, area_sum_list)
            # trilinear interpolation to get the interpolated features for lte mlp
            # direct return the results as tuples, and this will be decoupled in the lte mlp

            # reorganize the weighted out list and sum
            sum_out_list = [sum(weighted_outs) for weighted_outs in zip(*weighted_out_list)]
            final_out_list = []
            del sampled_delta_list, areas_list, area_sum_list, weighted_out_list
            torch.cuda.empty_cache()
            # sum_out_list = [0, ] * 3  # only for debug the low freq only forwarding
            for mae_feats, sum_out in zip(aggregated_mae_feats_multi_views, sum_out_list):
                final_out = sum_out + self.mlp_low.forward_low_freq_simple(mae_feats)
                final_out_list.append(final_out)
                # del mae_feats, low_freq, final_out
                # torch.cuda.empty_cache()
            return final_out_list
        else:
            raise NotImplementedError
        # image-level aggregation
        if self.feature_aggregation_type == "AllConcat":
            # concat the feats of all scales in encoded_feats for each view
            aggregated_encoded_feats_multi_views_concat = []
            for i in range(len(aggregated_encoded_feats_multi_views[0])):   # len(aggregated_encoded_feats_multi_views[0]) = 3, for axial, coronal, sagittal
                single_view_concat = torch.cat([aggregated_encoded_feats_multi_views[j][i] for j in range(len(aggregated_encoded_feats_multi_views))], dim=1)
                aggregated_encoded_feats_multi_views_concat.append(single_view_concat)
            # concat the encoded feats with the mae feats
            aggregated_feats_multi_views = [torch.cat([aggregated_mae_feats_multi_views[i], aggregated_encoded_feats_multi_views_concat[i]], dim=1) for i in range(len(aggregated_mae_feats_multi_views))]
            if use_mae_intensities:
                aggregated_feats_multi_views = [torch.cat([aggregated_feats_multi_views[i], sampled_mae_intensities[i]], dim=1) for i in range(len(aggregated_feats_multi_views))]
        elif self.feature_aggregation_type == "LastConcat":
            # concat the feats of the last scale in encoded_feats for each view
            aggregated_encoded_feats_multi_views_concat = []
            for i in range(len(aggregated_encoded_feats_multi_views[0])):
                single_view_concat = aggregated_encoded_feats_multi_views[-1][i]
                aggregated_encoded_feats_multi_views_concat.append(single_view_concat)
            # concat the encoded feats with the mae feats
            aggregated_feats_multi_views = [torch.cat([aggregated_mae_feats_multi_views[i], aggregated_encoded_feats_multi_views_concat[i]], dim=1) for i in range(len(aggregated_mae_feats_multi_views))]
            if use_mae_intensities:
                aggregated_feats_multi_views = [torch.cat([aggregated_feats_multi_views[i], sampled_mae_intensities[i]], dim=1) for i in range(len(aggregated_feats_multi_views))]
        elif self.feature_aggregation_type == "EndOnly":
            # only use the aggregated mae feats for each view
            aggregated_feats_multi_views = aggregated_mae_feats_multi_views
            if use_mae_intensities:
                aggregated_feats_multi_views = [torch.cat([aggregated_feats_multi_views[i], sampled_mae_intensities[i]], dim=1) for i in range(len(aggregated_feats_multi_views))]
        else:
            raise NotImplementedError
        # concat the aggregated_feats_multi_view with the sampled_coord_embedding
        if self.concat_coord_embedding:
            aggregated_feats_multi_views = [torch.cat([aggregated_feats_multi_views[i], sampled_coord_embedding[i]], dim=1) for i in range(len(aggregated_feats_multi_views))]
        return aggregated_feats_multi_views

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    def forward_single_liif_high(self, cell_bias_list, sampler, sampler_dict, unfold_feats, image_shape, sampled_delta_list, areas_list, area_sum_list):
        weighted_out_list = []
        for bias, sampled_deltas, areas in zip(cell_bias_list, sampled_delta_list, areas_list):
             sampled_feats = sampler.interpolate_sampled_feats(unfold_feats, size=image_shape,
                                                               sampler_dict=sampler_dict, bias=bias,
                                                               nearest=True,
                                                               padding_mode="zeros",
                                                               clamp=True)  # a list of 3
             weighted_outs = self.mlp_high.forward_high_freq_simple(sampled_feats, sampled_deltas, areas, area_sum_list)
             weighted_out_list.append(weighted_outs)
        return weighted_out_list

    def forward_single_lte_high(self, cell_bias_list, sampler, sampler_dict, unfold_feats_A, unfold_feats_f, image_shape, sampled_delta_list, areas_list, area_sum_list):
        weighted_out_list = []
        for bias, sampled_deltas, areas in zip(cell_bias_list, sampled_delta_list, areas_list):
             sampled_feats_A = sampler.interpolate_sampled_feats(unfold_feats_A, size=image_shape,
                                                               sampler_dict=sampler_dict, bias=bias,
                                                               nearest=True,
                                                               padding_mode="zeros",
                                                               clamp=True)  # a list of 3
             sampled_feats_f = sampler.interpolate_sampled_feats(unfold_feats_f, size=image_shape,
                                                                sampler_dict=sampler_dict, bias=bias,
                                                                nearest=True,
                                                                padding_mode="zeros",
                                                                clamp=True)
             weighted_outs = self.mlp_high.forward_high_freq_simple(sampled_feats_A, sampled_feats_f, sampled_deltas, areas, area_sum_list)
             weighted_out_list.append(weighted_outs)
        return weighted_out_list


class SimpleConcatBottleNeck(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.feature_processor = FeatureProcessor(config["FeatureProcessor"])


    def forward(self, mae_feats, down_sample_feats, sampled_coord_embedding, sampler_dict, **kwargs):
        aggregated_feats = self.feature_processor(mae_feats, down_sample_feats, sampled_coord_embedding, sampler_dict)
        return aggregated_feats



class FFCDoubleAggregateBottleNeck(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.ffc = NLayerFFCResNet(dim=config["FFCResnetBlock"]["dim"], n_layers=config["FFCResnetBlock"]["n_layers"])
        self.mae_upsample_n = np.log2(config["mae_feat_conv"]["scale_factor"]).astype(np.int32)
        self.mae_feat_conv_1 = self.create_mae_feat_conv(config["mae_feat_conv"])
        self.mae_feat_conv_2 = self.create_mae_feat_conv(config["mae_feat_conv"])
        # used as a projector from mae_feats to the same dim as the down_sample_feats
        self.feature_processor = FeatureProcessor(config["FeatureProcessor"])
        self.use_mae_intensities = config["FeatureProcessor"].get("use_mae_intensities", False)


    def forward(self, mae_feats, down_sample_feats, sampled_coord_embedding, sampler_dict, **kwargs):
        mae_feats_projected_1 = self.mae_feat_conv_1(mae_feats)
        mae_feats_projected_2 = self.mae_feat_conv_2(mae_feats)
        ffc_feats = self.ffc(mae_feats_projected_1 + down_sample_feats[-1])
        added_feats = ffc_feats + mae_feats_projected_2
        if self.use_mae_intensities:
            mae_intensities = kwargs["mae_intensities"]
        else:
            mae_intensities = None
        aggregated_feats = self.feature_processor(added_feats, down_sample_feats, sampled_coord_embedding, sampler_dict, use_mae_intensities=self.use_mae_intensities, mae_intensities=mae_intensities)
        return aggregated_feats
    def create_mae_feat_conv(self, config):
        if config["type"] == "Conv3D":
            return Conv(in_channels=config["in_channels"], out_channels=config["out_channels"], kernel_size=1, stride=1, padding=0, use_spectral_norm=config["use_spectral_norm"])
        elif config["type"] == "Identity":
            return nn.Identity()
        elif config["type"] == "TransposeConv3D":
            in_channels, out_channels = config["in_channels"], config["out_channels"]
            # upsample blocks
            # keep the channels the same, but upsample the scale
            blocks = [Conv(in_channels=in_channels, out_channels=in_channels, kernel_size=4, stride=2,
                                padding=1, transpose=True, use_spectral_norm=(config["norm_type"] == "SpectralNorm3D")),
                           self.create_norm_layer(config["norm_type"], out_channels),
                           nn.ReLU(True)] * self.mae_upsample_n
            # final block, change the channels only
            blocks.append(Conv(in_channels=in_channels, out_channels=out_channels, kernel_size=1, stride=1,
                                padding=0, transpose=True, use_spectral_norm=(config["norm_type"] == "SpectralNorm3D")),)
            return nn.Sequential(*blocks)
        else:
            raise NotImplementedError


class DoubleFFCDoubleAggregateBottleNeck(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.mae_upsample_n = np.log2(config["mae_feat_conv"]["scale_factor"]).astype(np.int32)
        self.ffc1 = NLayerFFCResNet(dim=config["FFCResnetBlock_1"]["dim"], n_layers=config["FFCResnetBlock_1"]["n_layers"])
        self.ffc2 = NLayerFFCResNet(dim=config["FFCResnetBlock_2"]["dim"], n_layers=config["FFCResnetBlock_2"]["n_layers"])
        self.mae_feat_conv_1 = self.create_mae_feat_conv(config["mae_feat_conv"])
        self.mae_feat_conv_2 = self.create_mae_feat_conv(config["mae_feat_conv"])
        # used as a projector from mae_feats to the same dim as the down_sample_feats
        self.feature_processor = FeatureProcessor(config["FeatureProcessor"])
        self.use_mae_intensities = config["FeatureProcessor"].get("use_mae_intensities", False)


    def forward(self, mae_feats, down_sample_feats, sampled_coord_embedding, sampler_dict, **kwargs):
        mae_feats_projected_1 = self.mae_feat_conv_1(mae_feats)
        mae_feats_projected_2 = self.mae_feat_conv_2(mae_feats)
        ffc_feats = self.ffc1(mae_feats_projected_1 + down_sample_feats[-1])
        stage_1_feats = ffc_feats + mae_feats_projected_1
        # stage 2 is implemented in a residual way
        ffc_feats_2 = self.ffc2(stage_1_feats + mae_feats_projected_2)
        stage_2_feats = ffc_feats_2 + stage_1_feats
        # mae_feats_projected_1 = self.mae_feat_conv_1(mae_feats)
        # mae_feats_projected_2 = self.mae_feat_conv_2(mae_feats)
        # ffc_feats = self.ffc1(mae_feats_projected_1 + down_sample_feats[-1])
        # stage_1_feats = ffc_feats + mae_feats_projected_2
        # # stage 2 is implemented in a residual way
        # ffc_feats_2 = self.ffc2(stage_1_feats)
        # stage_2_feats = ffc_feats_2 + stage_1_feats
        if self.use_mae_intensities:
            mae_intensities = kwargs["mae_intensities"]
        else:
            mae_intensities = None
        aggregated_feats = self.feature_processor(stage_2_feats, down_sample_feats, sampled_coord_embedding, sampler_dict, use_mae_intensities=self.use_mae_intensities, mae_intensities=mae_intensities)
        return aggregated_feats
    def create_mae_feat_conv(self, config):
        if config["type"] == "Conv3D":
            return Conv(in_channels=config["in_channels"], out_channels=config["out_channels"], kernel_size=1, stride=1, padding=0, use_spectral_norm=config["use_spectral_norm"])
        elif config["type"] == "Identity":
            return nn.Identity()
        elif config["type"] == "TransposeConv3D":
            in_channels, out_channels = config["in_channels"], config["out_channels"]
            # upsample blocks
            # keep the channels the same, but upsample the scale
            blocks = [Conv(in_channels=in_channels, out_channels=in_channels, kernel_size=4, stride=2,
                            padding=1, transpose=True, use_spectral_norm=config["use_spectral_norm"]),
                           nn.BatchNorm3d(in_channels),
                           nn.ReLU(True)] * self.mae_upsample_n
            # final block, change the channels only
            blocks.append(Conv(in_channels=in_channels, out_channels=out_channels, kernel_size=1, stride=1,
                                padding=0, transpose=True, use_spectral_norm=config["use_spectral_norm"]),)
            return nn.Sequential(*blocks)
        elif config["type"] == "TransposeConv3D-BN-RELU":
            in_channels, out_channels = config["in_channels"], config["out_channels"]
            # upsample blocks
            # keep the channels the same, but upsample the scale
            blocks = [Conv(in_channels=in_channels, out_channels=in_channels, kernel_size=4, stride=2,
                            padding=1, transpose=True, use_spectral_norm=config["use_spectral_norm"]),
                           nn.BatchNorm3d(in_channels),
                           nn.ReLU(True)] * self.mae_upsample_n
            # final block, change the channels only
            blocks.append(Conv(in_channels=in_channels, out_channels=out_channels, kernel_size=1, stride=1,
                                padding=0, transpose=True, use_spectral_norm=config["use_spectral_norm"]),)
            # append BN and ReLU
            blocks.append(nn.BatchNorm3d(out_channels))
            blocks.append(nn.ReLU(True))
            return nn.Sequential(*blocks)
        else:
            raise NotImplementedError



# def SN_Conv3d(*args, **kwargs):
#     return spectral_norm(nn.Conv3d(*args, **kwargs))
#
# def SN_Linear(*args, **kwargs):
#     return spectral_norm(nn.Linear(*args, **kwargs))


# -----------------------------------------------
#                 Basic Modules
# -----------------------------------------------

# # Vanilla ResNet block
# class ResBlock(nn.Module):
#     def __init__(self, in_channels: int, out_channels: int = None, use_spectral_norm: bool = True):
#         """
#         :param in_channels: is the number of channels in the input
#         :param out_channels: is the number of channels in the output
#         """
#         super().__init__()
#         if out_channels is None:
#             out_channels = in_channels
#
#         # Two successive convolutional layers
#         if use_spectral_norm:
#             conv_layers = [
#                 SN_Conv3d(in_channels, out_channels, 3, padding=1),
#                 nn.InstanceNorm3d(out_channels, eps=1e-6, affine=False),
#                 nn.LeakyReLU(0.2),
#                 SN_Conv3d(out_channels, out_channels, 3, padding=1),
#                 nn.InstanceNorm3d(out_channels, eps=1e-6, affine=False),
#                 nn.LeakyReLU(0.2),
#             ]
#         else:
#             conv_layers = [
#                 nn.Conv3d(in_channels, out_channels, 3, padding=1),
#                 nn.InstanceNorm3d(out_channels, eps=1e-6, affine=False),
#                 nn.LeakyReLU(0.2),
#                 nn.Conv3d(out_channels, out_channels, 3, padding=1),
#                 nn.InstanceNorm3d(out_channels, eps=1e-6, affine=False),
#                 nn.LeakyReLU(0.2),
#             ]
#         self.conv_layers = nn.Sequential(*conv_layers)
#
#         # `in_channels` to `out_channels` mapping layer for residual connection
#         if in_channels != out_channels:
#             if use_spectral_norm:
#                 self.shortcut = SN_Conv3d(in_channels, out_channels, 1, stride=1, padding=0)
#             else:
#                 self.shortcut = nn.Conv3d(in_channels, out_channels, 1, stride=1, padding=0)
#         else:
#             self.shortcut = nn.Identity()
#
#     def forward(self, x: torch.Tensor):
#         """
#         :param x: is the input feature map with shape `[batch_size, in_channels, depth, height, width]`
#         """
#         return self.shortcut(x) + self.conv_layers(x)
#
#
# # Upsampling layer
# class UpBlock(nn.Module):
#     def __init__(self, in_channels, out_channels, use_spectral_norm=False):
#         super().__init__()
#
#         if use_spectral_norm:
#             self.main = nn.Sequential(
#                 nn.LeakyReLU(0.2),
#                 nn.Upsample(scale_factor=2, mode='trilinear'),
#                 SN_Conv3d(in_channels, out_channels, 3, 1, 1, bias=False),
#             )
#         else:
#             self.main = nn.Sequential(
#                 nn.LeakyReLU(0.2),
#                 nn.Upsample(scale_factor=2, mode='trilinear'),
#                 nn.Conv3d(in_channels, out_channels, 3, 1, 1, bias=False),
#             )
#
#     def forward(self, feat):
#         return self.main(feat)

class SkipDecoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.decoder_blocks = nn.ModuleList()
        self.skip_connection = True
        levels = config["num_blocks"]
        final_channels = config["num_outs"]
        start_channels = config["in_channels"]
        channels_list = []
        use_spectral_norm = config.get("use_spectral_norm", False)
        self.middle_block = ResBlock(start_channels,  start_channels, use_spectral_norm=True)
        for i in range(levels):
            channels_list.append(start_channels // (2 ** i))
        channels = channels_list[0]
        for i in range(levels):
            # Add residual block: [previous channels + skip connections --> current channels]
            dec_layers = [ResBlock(channels_list[i] + channels, channels_list[i],
                                   use_spectral_norm=use_spectral_norm)]
            channels = channels_list[i]
            # After last residual block, up-sample at all levels except for the first one
            # out_channels = channels // 2  # if i != levels - 1 else final_channels
            if i != levels - 1:
                dec_layers.append(UpBlock(channels, channels, use_spectral_norm=use_spectral_norm))
            if i == levels - 1:
                dec_layers.append(SN_Conv3d(channels, final_channels, 3, padding=1))
                dec_layers.append(nn.Tanh())
            # Add them to the decoder of the U-Net
            self.decoder_blocks.append(nn.Sequential(*dec_layers))



    def forward(self, stage_2_feats, downsample_feats):
        # currently do not use stage_2_Feats for debugging
        x = self.middle_block(downsample_feats[-1])
        for module in self.decoder_blocks:
            x = torch.cat([x, downsample_feats.pop()], dim=1)
            x = module(x)
        return x

class DBADeconvBottleNeck(DoubleFFCDoubleAggregateBottleNeck):
    def __init__(self, config):
        super().__init__(config)
        # self.deconv = self.create_deconv(config["DBADeconv"])
        self.decoder = self.create_decoder(config["DBADeconv"])
        try:
            self.decoder_is_skip = self.decoder.skip_connection
        except Exception:
            self.decoder_is_skip = False
        self.quick_debug = config.get("quick_debug", False)

    @staticmethod
    def create_upsample_block(in_channels, out_channels, scale_factor=2.0):
        # do not use deconvolution, use the upsample block, then conv
        return nn.Sequential(
                # nn.LeakyReLU(0.2),
                nn.Upsample(scale_factor=scale_factor, mode='trilinear'),
                nn.Conv3d(in_channels, out_channels, 3, 1, 1, bias=False),
        )

    def create_skip_decoder(self, config):
        return SkipDecoder(config)




    def create_decoder(self, config):
        use_skip = config.get("skip_connection", False)
        if use_skip:
            use_skip = config["skip_connection"]["use"]
        if not use_skip:
            return self.create_deconv(config)
        else:
            return self.create_skip_decoder(config)




    def create_deconv(self, config):
        # up-sample blocks using deconvolution
        n_blocks = config["num_blocks"]
        in_channels = config["in_channels"]
        num_outs = config.get("num_outs", None)
        blocks = []
        for i in range(n_blocks):
            out_channels = in_channels // 2
            if num_outs is not None and i == n_blocks - 1:    # forced num_outs
                out_channels = num_outs
            blocks.append(nn.Sequential(
                self.create_upsample_block(in_channels, out_channels),
                nn.BatchNorm3d(out_channels),
                nn.LeakyReLU(0.2),
                ResBlock(out_channels, out_channels, use_spectral_norm=True)
            ))
            in_channels = out_channels
        return nn.Sequential(*blocks)

    def forward(self, mae_feats, down_sample_feats, sampled_coord_embedding, sampler_dict, **kwargs):
        if not self.quick_debug:
            mae_feats_projected_1 = self.mae_feat_conv_1(mae_feats)
            mae_feats_projected_2 = self.mae_feat_conv_2(mae_feats)
            ffc_feats = self.ffc1(mae_feats_projected_1 + down_sample_feats[-1])
            stage_1_feats = ffc_feats + mae_feats_projected_1
            # stage 2 is implemented in a residual way
            ffc_feats_2 = self.ffc2(stage_1_feats + mae_feats_projected_2)
            stage_2_feats = ffc_feats_2 + stage_1_feats
            # mae_feats_projected_1 = self.mae_feat_conv_1(mae_feats)
            # mae_feats_projected_2 = self.mae_feat_conv_2(mae_feats)
            # ffc_feats = self.ffc1(mae_feats_projected_1 + down_sample_feats[-1])
            # stage_1_feats = ffc_feats + mae_feats_projected_2
            # # stage 2 is implemented in a residual way
            # ffc_feats_2 = self.ffc2(stage_1_feats)
            # stage_2_feats = ffc_feats_2 + stage_1_feats
        else:
            stage_2_feats = self.mae_feat_conv_1(mae_feats)
        if self.decoder_is_skip:
            up_sampled_feats = self.decoder(stage_2_feats, down_sample_feats)
        else:
            up_sampled_feats = self.decoder(stage_2_feats)
        if self.use_mae_intensities:
            mae_intensities = kwargs["mae_intensities"]
        else:
            mae_intensities = None
        aggregated_feats = self.feature_processor(up_sampled_feats, down_sample_feats, sampled_coord_embedding, sampler_dict, use_mae_intensities=self.use_mae_intensities, mae_intensities=mae_intensities)
        return aggregated_feats




def create_down_sampler(config):
    if config["type"] == "Conv3D":
        return ConvDownSample(config)
    elif config["type"] == "Conv3DWithMAE":
        return ConvDownSampleWithMAE(config)
    else:
        raise NotImplementedError

def create_bottle_neck(config):
    if config["type"] == "SimpleConcat":
        return SimpleConcatBottleNeck(config)
    elif config["type"] == "FFCDoubleAggregate":
        return FFCDoubleAggregateBottleNeck(config)
    elif config["type"] == "2FFC2Aggregate":
        return DoubleFFCDoubleAggregateBottleNeck(config)
    elif config["type"] == "DBADeconv":
        return DBADeconvBottleNeck(config)
    else:
        raise NotImplementedError

class TSVI3DEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.DownSample = create_down_sampler(config["DownSampling"])
        self.BottleNeck = create_bottle_neck(config["BottleNeck"])
        self.test_downsample_cache = None   # avoid multi forward down-sampling of the same batch in test time

    def forward(self, batch, sampled_coord_embedding, sampler_dict):
        down_sample_feats = self.DownSample.forward_multi_features(batch["masked_image"], batch["mae_feats"])
        # torch.cuda.empty_cache()
        mae_feats = batch["mae_feats"]
        encoder_feats = self.BottleNeck(mae_feats, down_sample_feats, sampled_coord_embedding, sampler_dict, mae_intensities = batch["mae_intensities"])
        return encoder_feats

    def forward_single_test(self, batch, sampled_coord_embedding, sampler_dict):
        # only for test
        if self.test_downsample_cache is None:
            self.test_downsample_cache = self.DownSample.forward_multi_features(batch["masked_image"], batch["mae_feats"])
        down_sample_feats = self.test_downsample_cache
        mae_feats = batch["mae_feats"]
        encoder_feats = self.BottleNeck(mae_feats, down_sample_feats, sampled_coord_embedding, sampler_dict)
        return encoder_feats

    def empty_cache(self):
        self.test_downsample_cache = None
