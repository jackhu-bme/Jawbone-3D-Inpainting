import torch.nn as nn
import numpy as np

class NLayer3DDiscriminator(nn.Module):
    """
    Discriminator with 2D and 3D support
    in fact, it is still as 2D slice discriminator, but when the input is 3D, it will be sliced into 2D slices from 3 views
    then the 2D slices will be fed into the discriminator, gen the logit for each slice, and then the logit will be averaged
    across different slices and views to get the final logit for the 3D volume
    Note: the input channel is 4, 1 for original/synthesized image, 3 for coordinates from 3 views
    """
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.D = self.create_discriminator()

    def create_discriminator(self):
        # the
        kernel_size = self.config["kernel_size"]
        pad_size = int(np.ceil((kernel_size - 1.0) / 2))
        in_channels = self.config["in_channels"]
        middle_start_channels = self.config["middle_start_channels"]
        out_channels = self.config["out_channels"]
        n_layers = self.config["num_middle_layers"]
        layers = []
        # first layer
        layer = nn.Sequential(
            nn.Conv2d(in_channels=in_channels, out_channels=middle_start_channels, kernel_size=kernel_size, stride=2, padding=pad_size),
            nn.LeakyReLU(0.2, inplace=True),
        )
        layers.append(layer)
        # middle layer
        for i in range(n_layers):
            layer = nn.Sequential(
                nn.Conv2d(in_channels=middle_start_channels * 2**i, out_channels=middle_start_channels * 2**(i+1), kernel_size=kernel_size, stride=2, padding=pad_size),
                nn.BatchNorm2d(out_channels),
                nn.LeakyReLU(0.2, inplace=True),
            )
            layers.append(layer)
        # last layer
        layer = nn.Sequential(
            nn.Conv2d(in_channels=middle_start_channels * 2**n_layers, out_channels=out_channels, kernel_size=kernel_size, stride=1, padding=pad_size),
        )
        layers.append(layer)
        return nn.Sequential(*layers)

    @staticmethod
    def gen_permute_params(total_dims, slice_dim, save_dim_num=1):  # the fist dim (batch dim) be saved in the first place
        all_dim_list = list(range(total_dims))  # [0, 1, 2, 3, 4]
        dims_before_list = all_dim_list[save_dim_num: slice_dim]  # [1] for slice_dim = 2
        dims_after_list = all_dim_list[slice_dim + 1:]  # [3, 4] for slice_dim = 2
        new_order = list(range(save_dim_num)) + [slice_dim, ] + dims_before_list + dims_after_list  # [0, 2, 1, 3, 4]
        # return as a tuple
        return tuple(new_order)

    def forward_simple(self, std_slices):
        # std_slices stands for 2d slices with shape (B, C, H, W)
        mid_feats = []
        n_dis_layers = len(self.D)
        outs = None
        for i, block in enumerate(self.D):
            std_slices = block(std_slices)
            if i != n_dis_layers - 1:  # the outs are not needed in mid_feats
                mid_feats.append(std_slices)
            else:
                outs = std_slices
        return outs, mid_feats



    def forward_slices(self, slices, slice_dim=None):
        # shape: (B, C, H, W, D)
        # slice_dim: the dimension to slice, 2 for H, 3 for W, 4 for D
        # permute the slice dim right after batch dim
        # then reshape to (B * slice_dim, C, h, w)
        # gen logit of each slice, outs: (B * slice_dim, C, h_6, w_6); mid_feats: [(B * slice_dim, C, h_i, w_i)] for i in range (1, 6)
        # return the outs and mid_feats
        permute_params = self.gen_permute_params(total_dims=5, slice_dim=slice_dim)    # todo: this implementation is ugly, find a better way
        slices = slices.permute(permute_params)
        slices_permuted_shape = slices.shape
        slices = slices.reshape(-1, slices_permuted_shape[2], slices_permuted_shape[3], slices_permuted_shape[4])
        outs, mid_feats = self.D.foward_simple(slices)
        return outs, mid_feats



    def forward_slices_list(self, slices_list):
        assert  len(slices_list) == 3, "the length of slices list should be 3, the 3 views of the 3D volume"
        # shape: (B, C, H, W, D)
        outs_list = []
        mid_feats_list = []
        for i, slices in enumerate(slices_list):
            assert len(slices.shape) == 5, "the shape of slices should be (B, C, H, W, D)"
            outs, mid_feats = self.forward_slices(slices, slice_dim=i+2)
            outs_list.append(outs)
            mid_feats_list.append(mid_feats)
        return outs_list, mid_feats_list


    def forward_volume(self, volume):
        """convert to slices list, by splitting on each view, combined in a list, and then feed into forward_slices"""
        # shape of each volume: (B, C, H, W, D)
        assert len(volume.shape) == 5, "the shape of the volume should be (B, C, H, W, D)"
        outs_list = []
        mid_feats_list = []
        for i in range(3):
            outs, mid_feats = self.forward_slices(volume, slice_dim=i+2)
            outs_list.append(outs)
            mid_feats_list.append(mid_feats)
        return outs_list, mid_feats_list


    def forward(self, inputs, input_type="SliceSampler"):
        # inputs: (B, C, H, W, D) tensor or a list of 3 tensors, each with shape (B, C, H, W, D)
        # optional input_type: "SliceSampler" or "Patch3DSampler"
        # the input type indicates the data shape type, but no sampling process is contained in discriminator
        # the sampling process is done in the sampler, before fed into the discriminator
        if input_type == "SliceSampler":
            assert isinstance(inputs, list) and len(inputs) == 3, "the input type should be a list of 3 tensors"
            return self.forward_slices_list(inputs)
        elif input_type == "Patch3DSampler":
            assert isinstance(inputs, torch.Tensor), "the input type should be a tensor"
            return self.forward_volume(inputs)
        else:
            raise NotImplementedError("the input type is not supported")


# todo: try more discriminators like the ffc n layer discriminator, adapt them to 3D
# https://github.com/NiFangBaAGe/CoordFill/blob/5cbc8221a94416de35eba2baeb45b3cb77bc08fb/models/ffc.py



# reference code from 2d discriminator
# class NLayerDiscriminator(nn.Module):
#     def __init__(self, config):
#         super().__init__()
#         kw = 4
#         padw = int(np.ceil((kw - 1.0) / 2))
#         input_nc = config['input_nc']
#
#         self.conv1 = nn.Sequential(
#             nn.Conv2d(in_channels=input_nc, out_channels=64, kernel_size=kw, stride=2, padding=padw),
#             nn.LeakyReLU(0.2, inplace=True),
#         )
#
#         self.act = nn.LeakyReLU(0.2, inplace=True)
#         self.conv2 = nn.Conv2d(in_channels=64, out_channels=128, kernel_size=kw, stride=2, padding=padw)
#         self.bn2 = nn.BatchNorm2d(128)
#
#         self.conv3 = nn.Conv2d(in_channels=128, out_channels=256, kernel_size=kw, stride=2, padding=padw)
#         self.bn3 = nn.BatchNorm2d(256)
#
#         self.conv4 = nn.Conv2d(in_channels=256, out_channels=512, kernel_size=kw, stride=2, padding=padw)
#         self.bn4 = nn.BatchNorm2d(512)
#
#         self.conv5 = nn.Conv2d(in_channels=512, out_channels=512, kernel_size=kw, stride=1, padding=padw)
#         self.bn5 = nn.BatchNorm2d(512)
#
#         self.conv6 = nn.Conv2d(512, 1, kernel_size=kw, stride=1, padding=padw)
#
#     def forward(self, x):
#         conv1 = self.conv1(x)
#
#         conv2 = self.conv2(conv1)
#         conv2 = self.bn2(conv2)
#         conv2 = self.act(conv2)
#
#         conv3 = self.conv3(conv2)
#         conv3 = self.bn3(conv3)
#         conv3 = self.act(conv3)
#
#         conv4 = self.conv4(conv3)
#         conv4 = self.bn4(conv4)
#         conv4 = self.act(conv4)
#
#         conv5 = self.conv5(conv4)
#         conv5 = self.bn5(conv5)
#         conv5 = self.act(conv5)
#
#         conv6 = self.conv6(conv5)
#
#         outputs = conv6
#
#         return outputs, [conv1, conv2, conv3, conv4, conv5]




