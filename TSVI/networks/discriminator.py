import torch.nn as nn
import numpy as np
import torch

from .ffc2d import FFCNLayerDiscriminator

from .modules import DownBlock, SN_Conv3d

def create_discriminator(config):
    if config["type"] == "NLayerDisWith3DSupport":
        return NLayer3DDiscriminator(config)
    elif config["type"] == "FFCNLayerDiscriminator":
        return FFCNLayer3DDiscriminator(config)
    elif config["type"] == "NLayerTrue3DDiscriminator":
        return NLayerTrue3DDiscriminator(config)
    elif config["type"] == "CombinedDiscriminator":
        return CombinedDiscriminator(config)
    elif config["type"] == "CombinedGLDiscriminator":
        return CombinedGLDiscriminator(config)
    elif config["type"] == "UnetDiscriminator":
        return UnetDiscriminator(config)
    else:
        return NotImplementedError


def create_unet_discriminator(config):
    ndf = 16
    nfc_multi = {8: 8, 16: 4, 32: 2, 64: 1}
    use_spectral_norm = True
    nfc = {}
    for k, v in nfc_multi.items():
        nfc[k] = int(v * ndf)

    # Network structure
    blocks = nn.Sequential(
        SN_Conv3d(1, nfc[64], 3, 1, 1, bias=False),
        DownBlock(nfc[64], nfc[32], use_spectral_norm=use_spectral_norm),
        DownBlock(nfc[32], nfc[16], use_spectral_norm=use_spectral_norm),
        DownBlock(nfc[16], nfc[8], use_spectral_norm=use_spectral_norm),
        SN_Conv3d(nfc[8], 1, 1, 1, 0, bias=False)
    )

    return blocks


class UnetDiscriminator(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.D = create_unet_discriminator(config)
        self.true_3d = True
        self.config = config
        self.use_coords = config.get("use_coords", False)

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

    def forward_patch(self, slices, coords=None):
        # shape: (B, C, H, W, D)
        # return the outs and mid_feats
        if coords is not None and self.use_coords:
            if not self.use_coord_embeddings:
                coords = coords[:, :3]  # only use the first 3 coords, not the embeddings
            slices = torch.cat([slices, coords], dim=1)
        outs, mid_feats = self.forward_simple(slices)
        return outs, mid_feats

    @staticmethod
    def clone_list(tensor_list):
        return [tensor.clone() for tensor in tensor_list]

    def forward_list(self, slices_list, coords=None):
        assert len(slices_list) == 3, "the length of slices list should be 3, the 3 views of the 3D volume"
        # shape: (B, C, H, W, D)
        assert len(slices_list[0].shape) == 5, "the shape of slices should be (B, C, H, W, D)"
        outs_list = []
        mid_feats_list = []
        for i in range(3):
            outs, mid_feats = self.forward_patch(slices_list[i], coords[i])
            outs_list.append(outs)
            mid_feats_list.append(mid_feats)
        return outs_list, mid_feats_list

    def forward(self, inputs, input_type="Patch3DSampler", coords=None, **kwargs):
        # inputs: (B, C, H, W, D) tensor or a list of 3 tensors, each with shape (B, C, H, W, D)
        # optional input_type: "SliceSampler" or "Patch3DSampler"
        # the input type indicates the data shape type, but no sampling process is contained in discriminator
        # the sampling process is done in the sampler, before fed into the discriminator
        if input_type == "Patch3DSampler" or input_type == "LowRes3DSampler":
            assert isinstance(inputs, list) and len(inputs) == 3, "the input type should be a list of 3 tensors"
            return self.forward_list(inputs, coords)
        else:
            raise NotImplementedError("the input type is not supported")






def create_global_rep_extractor(config):
    if config["type"] == "Conv3DExtractor":
        return Conv3DExtractor(config)





def spectral_norm(module, mode=True):
    if mode:
        return nn.utils.spectral_norm(module)

    return module

def create_norm_layer_2d(norm_type, out_channels):
    if norm_type == "BatchNorm2D":
        return nn.BatchNorm2d(out_channels)
    elif norm_type == "SpectralNorm2D":
        return nn.Identity() # this will enable the spectral norm in the Conv class, here just need to add Identity
    elif norm_type == "BN+SN":
        return nn.BatchNorm2d(out_channels)
    elif norm_type == "InstanceNorm2D":
        return nn.InstanceNorm2d(out_channels, eps=1e-05, affine=False)
    elif norm_type == "IN+SN":
        return nn.InstanceNorm2d(out_channels, eps=1e-05, affine=False)
    else:
        raise NotImplementedError

def create_norm_layer_3d(norm_type, out_channels):
    if norm_type == "BatchNorm3D":
        return nn.BatchNorm3d(out_channels)
    elif norm_type == "SpectralNorm3D":
        return nn.Identity() # this will enable the spectral norm in the Conv class, here just need to add Identity
    elif norm_type == "BN+SN":
        return nn.BatchNorm3d(out_channels)
    elif norm_type == "InstanceNorm3D":
        return nn.InstanceNorm3d(out_channels, eps=1e-6, affine=False)
    elif norm_type == "IN+SN":
        return nn.InstanceNorm3d(out_channels, eps=1e-6, affine=False)
    else:
        raise NotImplementedError



class Conv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, transpose=False,
                 use_spectral_norm=False):
        super(Conv2d, self).__init__()
        self.out_channels = out_channels
        if transpose:
            self.conv = nn.ConvTranspose2d(in_channels, out_channels,
                                           kernel_size=kernel_size, stride=stride,
                                           padding=padding, bias=not use_spectral_norm)
        else:
            self.conv = nn.Conv2d(in_channels, out_channels,
                                  kernel_size=kernel_size, stride=stride,
                                  padding=padding, bias=not use_spectral_norm)
        if use_spectral_norm:
            self.conv = spectral_norm(self.conv)

    def forward(self, x):
        return self.conv(x)


class Conv3d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, transpose=False,
                 use_spectral_norm=False):
        super(Conv3d, self).__init__()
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


class GatedConv3d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, transpose=False,
                 use_spectral_norm=False):
        super(GatedConv3d, self).__init__()
        self.out_channels = out_channels
        self.use_spectral_norm = use_spectral_norm

        if transpose:
            self.conv = nn.ConvTranspose3d(in_channels, out_channels,
                                           kernel_size=kernel_size, stride=stride,
                                           padding=padding, bias=not use_spectral_norm)
            self.gate = nn.ConvTranspose3d(in_channels, out_channels,
                                           kernel_size=kernel_size, stride=stride,
                                           padding=padding, bias=not use_spectral_norm)
        else:
            self.conv = nn.Conv3d(in_channels, out_channels,
                                  kernel_size=kernel_size, stride=stride,
                                  padding=padding, bias=not use_spectral_norm)
            self.gate = nn.Conv3d(in_channels, out_channels,
                                  kernel_size=kernel_size, stride=stride,
                                  padding=padding, bias=not use_spectral_norm)

        if use_spectral_norm:
            self.conv = spectral_norm(self.conv)
            self.gate = spectral_norm(self.gate)

        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        conv_out = self.conv(x)
        gate_out = self.sigmoid(self.gate(x))
        return conv_out * gate_out



class CombinedDiscriminator(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.patch_D = create_discriminator(config["patch_dis"])
        self.slice_D = create_discriminator(config["slice_dis"])
        self.low_res_D = create_discriminator(config["low_res_dis"])
        self.return_list = config.get("return_list", False)
        self.true_3d = self.patch_D.true_3d

    def forward(self, inputs, input_type="SliceSampler", coords=None, **kwargs):
        # inputs: (B, C, H, W, D) tensor or a list of 3 tensors, each with shape (B, C, H, W, D)
        # optional input_type: "SliceSampler" or "Patch3DSampler"
        # the input type indicates the data shape type, but no sampling process is contained in discriminator
        # the sampling process is done in the sampler, before fed into the discriminator
        if input_type == "SliceSampler" or input_type == "Patch3DSampler" or input_type == "LowRes3DSampler":
            assert isinstance(inputs, list) and len(inputs) == 3, "the input type should be a list of 3 tensors"
            if input_type == "SliceSampler":
                return self.slice_D(inputs, input_type, coords)
            elif input_type == "Patch3DSampler":
                return self.patch_D(inputs, input_type, coords)
            elif input_type == "LowRes3DSampler":
                return self.low_res_D(inputs, input_type, coords)
            else:
                raise NotImplementedError("the input type is not supported")
        else:
            raise NotImplementedError("the input type is not supported")


class CombinedGLDiscriminator(CombinedDiscriminator):
    def __init__(self, config):
        super().__init__(config)
        self.global_rep_extractor = create_global_rep_extractor(config["global_rep_extractor"])
        self.interpolation_type = config.get("interpolation_type", "trilinear")

    def forward(self, inputs, input_type="SliceSampler", coords=None, **kwargs):
        masked_img = kwargs.get("masked_img", None)
        global_reps = self.global_rep_extractor(masked_img)
        sampler_dict = kwargs.get("sampler_dict", None)
        if sampler_dict is not None and masked_img is not None:
            sampler = sampler_dict["sampler_obj"]
            sampled_reps = sampler.interpolate_sampled_feats(global_reps, size=sampler_dict["image_shape"],
                                                             sampler_dict=sampler_dict, nearest=not (self.interpolation_type == "trilinear"))
            # concat the inputs with the sampled_reps
            if isinstance(inputs, list):
                assert len(inputs) == 3, "the input should be a list of 3 tensors"
                assert len(sampled_reps) == 3, "the sampled reps should be a list of 3 tensors"
                inputs = [torch.cat([inputs[i], sampled_reps[i]], dim=1) for i in range(3)] # todo: check if the dim is correct
        else:
            raise NotImplementedError("the sampler and masked image should be offer when using the combined GL discriminator")
        if input_type == "SliceSampler" or input_type == "Patch3DSampler" or input_type == "LowRes3DSampler":
            assert isinstance(inputs, list) and len(inputs) == 3, "the input type should be a list of 3 tensors"
            if input_type == "SliceSampler":
                return self.slice_D(inputs, input_type, coords)
            elif input_type == "Patch3DSampler":
                return self.patch_D(inputs, input_type, coords)
            elif input_type == "LowRes3DSampler":
                return self.low_res_D(inputs, input_type, coords)
            else:
                raise NotImplementedError("the input type is not supported")
        else:
            raise NotImplementedError("the input type is not supported")


class Conv3DExtractor(nn.Module):
    def __init__(self, config):
        super().__init__()
        if config["conv_type"] == "Conv3D":
            self.extractor = self.create_conv_extractor(config)
        elif config["conv_type"] == "GatedConv3D":
            self.extractor = self.create_gated_conv_extractor(config)
        else:
            raise NotImplementedError(f"the conv type {config['conv_type']} is not supported")

    @staticmethod
    def create_conv_extractor(config):
        kernel_size = config["kernel_size"]
        init_kernel_size = config.get("init_kernel_size", None)
        if init_kernel_size is None:
            init_kernel_size = kernel_size
        pad_size = int(np.ceil((kernel_size - 1.0) / 2))
        init_pad_size = int(np.ceil((init_kernel_size - 1.0) / 2))
        in_channels = config["in_channels"]
        n_layers = config["num_layers"]
        layers = []
        # first layer
        layer = nn.Sequential(
            Conv3d(in_channels=in_channels, out_channels=in_channels * 2, kernel_size=init_kernel_size, stride=2, padding=init_pad_size),
            nn.BatchNorm3d(in_channels * 2),
            nn.LeakyReLU(0.2, inplace=True),
        )
        layers.append(layer)
        # middle layer
        for i in range(1, n_layers - 1):
            layer = nn.Sequential(
                Conv3d(in_channels=in_channels * 2**i, out_channels=in_channels * 2**(i+1), kernel_size=kernel_size, stride=2, padding=pad_size),
                nn.BatchNorm3d(in_channels * 2**(i+1)),
                nn.LeakyReLU(0.2, inplace=True),
            )
            layers.append(layer)
        # last layer
        layer = nn.Sequential(
            Conv3d(in_channels=in_channels * 2**(n_layers - 1), out_channels=in_channels * 2**n_layers, kernel_size=kernel_size, stride=1, padding=pad_size),
        )
        layers.append(layer)
        return nn.Sequential(*layers)

    @staticmethod
    def create_gated_conv_extractor(config):
        kernel_size = config["kernel_size"]
        init_kernel_size = config.get("init_kernel_size", None)
        if init_kernel_size is None:
            init_kernel_size = kernel_size
        pad_size = int(np.ceil((kernel_size - 1.0) / 2))
        init_pad_size = int(np.ceil((init_kernel_size - 1.0) / 2))
        in_channels = config["in_channels"]
        n_layers = config["num_layers"]
        layers = []
        # first layer
        layer = nn.Sequential(
            GatedConv3d(in_channels=in_channels, out_channels=in_channels * 2, kernel_size=init_kernel_size, stride=2,
                   padding=init_pad_size),
            nn.BatchNorm3d(in_channels * 2),
            nn.LeakyReLU(0.2, inplace=True),
        )
        layers.append(layer)
        # middle layer
        for i in range(1, n_layers - 1):
            layer = nn.Sequential(
                GatedConv3d(in_channels=in_channels * 2 ** i, out_channels=in_channels * 2 ** (i + 1),
                       kernel_size=kernel_size, stride=2, padding=pad_size),
                nn.BatchNorm3d(in_channels * 2 ** (i + 1)),
                nn.LeakyReLU(0.2, inplace=True),
            )
            layers.append(layer)
        # last layer
        layer = nn.Sequential(
            GatedConv3d(in_channels=in_channels * 2 ** (n_layers - 1), out_channels=in_channels * 2 ** n_layers,
                   kernel_size=kernel_size, stride=1, padding=pad_size),
        )
        layers.append(layer)
        return nn.Sequential(*layers)

    def forward(self, x):
        return self.extractor(x)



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
        self.use_coords = config.get("use_coords", True)
        self.use_coord_embeddings = config.get("use_coord_embeddings", True)
        self.norm_type = config.get("norm_type", "BatchNorm2D")
        self.use_spectral_norm = (config["norm_type"] in ["SpectralNorm2D", "BN+SN", "IN+SN"])
        self.D = self.create_discriminator()
        self.true_3d = False


    def create_discriminator(self):
        # the
        kernel_size = self.config["kernel_size"]
        init_kernel_size = self.config.get("init_kernel_size", None)
        if init_kernel_size is None:
            init_kernel_size = kernel_size
        pad_size = int(np.ceil((kernel_size - 1.0) / 2))
        init_pad_size = int(np.ceil((init_kernel_size - 1.0) / 2))
        in_channels = self.config["in_channels"]
        middle_start_channels = self.config["middle_start_channels"]
        out_channels = self.config["out_channels"]
        n_layers = self.config["num_middle_layers"]
        layers = []
        # first layer
        layer = nn.Sequential(
            Conv2d(in_channels=in_channels, out_channels=middle_start_channels, kernel_size=init_kernel_size, stride=2, padding=init_pad_size, use_spectral_norm=self.use_spectral_norm),
            create_norm_layer_2d(self.norm_type, middle_start_channels),
            nn.LeakyReLU(0.2, inplace=True),
        )
        layers.append(layer)
        # middle layer
        for i in range(n_layers):
            layer = nn.Sequential(
                Conv2d(in_channels=middle_start_channels * 2**i, out_channels=middle_start_channels * 2**(i+1), kernel_size=kernel_size, stride=2, padding=pad_size, use_spectral_norm=self.use_spectral_norm),
                create_norm_layer_2d(self.norm_type, middle_start_channels * 2**(i+1)),
                # nn.BatchNorm2d(middle_start_channels * 2**(i+1)),
                nn.LeakyReLU(0.2, inplace=True),
            )
            layers.append(layer)
        # last layer
        layer = nn.Sequential(
            Conv2d(in_channels=middle_start_channels * 2**n_layers, out_channels=out_channels, kernel_size=kernel_size, stride=1, padding=pad_size, use_spectral_norm=self.use_spectral_norm),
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



    def forward_slices(self, slices, coords=None, slice_dim=None):
        # shape: (B, C, H, W, D) , suitable for both slice data and the volume data (which is seen as slices from 3 views)
        # slice_dim: the dimension to slice, 2 for H, 3 for W, 4 for D
        # permute the slice dim right after batch dim
        # then reshape to (B * slice_dim, C, h, w)
        # gen logit of each slice, outs: (B * slice_dim, C, h_6, w_6); mid_feats: [(B * slice_dim, C, h_i, w_i)] for i in range (1, 6)
        # return the outs and mid_feats
        if coords is not None and self.use_coords:
            if not self.use_coord_embeddings:
                coords = coords[:, :3]  # only use the first 3 coords, not the embeddings
            slices = torch.cat([slices, coords], dim=1)
        permute_params = self.gen_permute_params(total_dims=5, slice_dim=slice_dim)    # todo: this implementation is ugly, find a better way
        slices = slices.permute(permute_params)
        slices_permuted_shape = slices.shape
        slices = slices.reshape(-1, slices_permuted_shape[2], slices_permuted_shape[3], slices_permuted_shape[4])
        outs, mid_feats = self.forward_simple(slices)
        return outs, mid_feats


    def forward_list(self, slices_list, coords=None):
        assert  len(slices_list) == 3, "the length of slices list should be 3, the 3 views of the 3D volume"
        # shape: (B, C, H, W, D)
        outs_list = []
        mid_feats_list = []
        for i, slices in enumerate(slices_list):
            assert len(slices.shape) == 5, "the shape of slices should be (B, C, H, W, D)"
            outs, mid_feats = self.forward_slices(slices, coords[i], slice_dim=i+2)
            outs_list.append(outs)
            mid_feats_list.append(mid_feats)
        return outs_list, mid_feats_list


    def forward(self, inputs, input_type="SliceSampler", coords=None):
        # inputs: (B, C, H, W, D) tensor or a list of 3 tensors, each with shape (B, C, H, W, D)
        # optional input_type: "SliceSampler" or "Patch3DSampler"
        # the input type indicates the data shape type, but no sampling process is contained in discriminator
        # the sampling process is done in the sampler, before fed into the discriminator
        if input_type == "SliceSampler" or input_type == "Patch3DSampler":
            assert isinstance(inputs, list) and len(inputs) == 3, "the input type should be a list of 3 tensors"
            return self.forward_list(inputs, coords)
        else:
            raise NotImplementedError("the input type is not supported")



# todo: try more discriminators like the ffc n layer discriminator, adapt them to 3D
# https://github.com/NiFangBaAGe/CoordFill/blob/5cbc8221a94416de35eba2baeb45b3cb77bc08fb/models/ffc.py


class FFCNLayer3DDiscriminator(nn.Module):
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
        self.true_3d = False

    def create_discriminator(self):
        return FFCNLayerDiscriminator(self.config)

    @staticmethod
    def gen_permute_params(total_dims, slice_dim, save_dim_num=1):  # the fist dim (batch dim) be saved in the first place
        all_dim_list = list(range(total_dims))  # [0, 1, 2, 3, 4]
        dims_before_list = all_dim_list[save_dim_num: slice_dim]  # [1] for slice_dim = 2
        dims_after_list = all_dim_list[slice_dim + 1:]  # [3, 4] for slice_dim = 2
        new_order = list(range(save_dim_num)) + [slice_dim, ] + dims_before_list + dims_after_list  # [0, 2, 1, 3, 4]
        # return as a tuple
        return tuple(new_order)

    def forward_simple(self, std_slices):
        return self.D(std_slices)

    def forward_slices(self, slices, coords=None, slice_dim=None):
        # shape: (B, C, H, W, D) , suitable for both slice data and the volume data (which is seen as slices from 3 views)
        # slice_dim: the dimension to slice, 2 for H, 3 for W, 4 for D
        # permute the slice dim right after batch dim
        # then reshape to (B * slice_dim, C, h, w)
        # gen logit of each slice, outs: (B * slice_dim, C, h_6, w_6); mid_feats: [(B * slice_dim, C, h_i, w_i)] for i in range (1, 6)
        # return the outs and mid_feats
        if coords is not None:
            slices = torch.cat([slices, coords], dim=1)
        permute_params = self.gen_permute_params(total_dims=5, slice_dim=slice_dim)    # todo: this implementation is ugly, find a better way
        slices = slices.permute(permute_params)
        slices_permuted_shape = slices.shape
        slices = slices.reshape(-1, slices_permuted_shape[2], slices_permuted_shape[3], slices_permuted_shape[4])
        outs, mid_feats = self.forward_simple(slices)
        return outs, mid_feats


    def forward_list(self, slices_list, coords=None):
        assert  len(slices_list) == 3, "the length of slices list should be 3, the 3 views of the 3D volume"
        # shape: (B, C, H, W, D)
        outs_list = []
        mid_feats_list = []
        for i, slices in enumerate(slices_list):
            assert len(slices.shape) == 5, "the shape of slices should be (B, C, H, W, D)"
            outs, mid_feats = self.forward_slices(slices, coords[i], slice_dim=i+2)
            outs_list.append(outs)
            mid_feats_list.append(mid_feats)
        return outs_list, mid_feats_list


    def forward(self, inputs, input_type="SliceSampler", coords=None):
        # inputs: (B, C, H, W, D) tensor or a list of 3 tensors, each with shape (B, C, H, W, D)
        # optional input_type: "SliceSampler" or "Patch3DSampler"
        # the input type indicates the data shape type, but no sampling process is contained in discriminator
        # the sampling process is done in the sampler, before fed into the discriminator
        if input_type == "SliceSampler" or input_type == "Patch3DSampler":
            assert isinstance(inputs, list) and len(inputs) == 3, "the input type should be a list of 3 tensors"
            return self.forward_list(inputs, coords)
        else:
            raise NotImplementedError("the input type is not supported")





class NLayerTrue3DDiscriminator(nn.Module):
    """
    Discriminator dealing with 3d image patch only, and use 3d conv directly
    Note: the input channel is 4, 1 for original/synthesized image, 3 for coordinates from 3 views
    when coordinate embedding is used, the input channel is 1+3+3*num_embeddings
    """
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.use_coords = config.get("use_coords", True)
        self.use_coord_embeddings = config.get("use_coord_embeddings", True)
        self.norm_type = config.get("norm_type", "BatchNorm3D")
        self.use_spectral_norm = (config["norm_type"] in ["SpectralNorm3D", "BN+SN", "IN+SN"])
        self.D = self.create_discriminator()
        self.true_3d = True


    def create_discriminator(self):
        # the
        kernel_size = self.config["kernel_size"]
        init_kernel_size = self.config.get("init_kernel_size", None)
        if init_kernel_size is None:
            init_kernel_size = kernel_size
        pad_size = int(np.ceil((kernel_size - 1.0) / 2))
        init_pad_size = int(np.ceil((init_kernel_size - 1.0) / 2))
        in_channels = self.config["in_channels"]
        middle_start_channels = self.config["middle_start_channels"]
        out_channels = self.config["out_channels"]
        n_layers = self.config["num_middle_layers"]
        layers = []
        # first layer
        layer = nn.Sequential(
            Conv3d(in_channels=in_channels, out_channels=middle_start_channels, kernel_size=init_kernel_size, stride=2, padding=init_pad_size, use_spectral_norm=self.use_spectral_norm),
            create_norm_layer_3d(self.norm_type, middle_start_channels),
            nn.LeakyReLU(0.2, inplace=True),
        )
        layers.append(layer)
        # middle layer
        for i in range(n_layers):
            layer = nn.Sequential(
                Conv3d(in_channels=middle_start_channels * 2**i, out_channels=middle_start_channels * 2**(i+1), kernel_size=kernel_size, stride=2, padding=pad_size, use_spectral_norm=self.use_spectral_norm),
                create_norm_layer_3d(self.norm_type, middle_start_channels * 2**(i+1)),
                # nn.BatchNorm2d(middle_start_channels * 2**(i+1)),
                nn.LeakyReLU(0.2, inplace=True),
            )
            layers.append(layer)
        # last layer
        layer = nn.Sequential(
            Conv3d(in_channels=middle_start_channels * 2**n_layers, out_channels=out_channels, kernel_size=kernel_size, stride=1, padding=pad_size, use_spectral_norm=self.use_spectral_norm),
        )
        layers.append(layer)
        return nn.Sequential(*layers)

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

    def forward_patch(self, slices, coords=None):
        # shape: (B, C, H, W, D)
        # return the outs and mid_feats
        if coords is not None and self.use_coords:
            if not self.use_coord_embeddings:
                coords = coords[:, :3]  # only use the first 3 coords, not the embeddings
            slices = torch.cat([slices, coords], dim=1)
        outs, mid_feats = self.forward_simple(slices)
        return outs, mid_feats

    @staticmethod
    def clone_list(tensor_list):
        return [tensor.clone() for tensor in tensor_list]

    def forward_list(self, slices_list, coords=None):
        assert  len(slices_list) == 3, "the length of slices list should be 3, the 3 views of the 3D volume"
        # shape: (B, C, H, W, D)
        assert len(slices_list[0].shape) == 5, "the shape of slices should be (B, C, H, W, D)"
        outs_list = []
        mid_feats_list = []
        for i  in range(3):
            outs, mid_feats = self.forward_patch(slices_list[i], coords[i])
            outs_list.append(outs)
            mid_feats_list.append(mid_feats)
        return outs_list, mid_feats_list


    def forward(self, inputs, input_type="Patch3DSampler", coords=None):
        # inputs: (B, C, H, W, D) tensor or a list of 3 tensors, each with shape (B, C, H, W, D)
        # optional input_type: "SliceSampler" or "Patch3DSampler"
        # the input type indicates the data shape type, but no sampling process is contained in discriminator
        # the sampling process is done in the sampler, before fed into the discriminator
        if input_type == "Patch3DSampler" or input_type == "LowRes3DSampler":
            assert isinstance(inputs, list) and len(inputs) == 3, "the input type should be a list of 3 tensors"
            return self.forward_list(inputs, coords)
        else:
            raise NotImplementedError("the input type is not supported")
