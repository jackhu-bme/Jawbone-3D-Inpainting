import torch.nn as nn
import torch.nn.functional as F
import torch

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

class ConvDownSample(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.blocks = self.create_blocks(config)
        self.use_spectral_norm = (config["norm_type"] == "SpectralNorm3d")

    def create_blocks(self, config):
        blocks = []
        # first layer
        out_channels = config["out_channels"] / (2 ** (config["num_blocks"] - 1))
        block = nn.Sequential(
            nn.ReflectionPad3d(3),
            Conv(in_channels=config["in_channels"], out_channels=out_channels, kernel_size=7, stride=1, padding=0, use_spectral_norm=self.use_spectral_norm),
            nn.Conv3d(in_channels=config["in_channels"], out_channels=out_channels, kernel_size=7, stride=1, padding=0),
            self.create_norm_layer(config["norm_type"], out_channels),
            nn.ReLU(True)
        )
        blocks.append(block)
        # other layers
        for i in range(config["num_blocks"] - 1):
            in_channels = out_channels # same as the last layer
            out_channels = in_channels * 2
            block = nn.Sequential(
                Conv(in_channels=in_channels, out_channels=out_channels, kernel_size=3, stride=2, padding=1, use_spectral_norm=self.use_spectral_norm),
                self.create_norm_layer(config["norm_type"], out_channels),
                nn.ReLU(True)
            )
            blocks.append(block)
        return nn.Sequential(*blocks)

    @staticmethod
    def create_norm_layer(norm_type, out_channels):
        if norm_type == "BatchNorm3d":
            return nn.BatchNorm3d(out_channels)
        elif norm_type == "SpectralNorm3d":
            return nn.Identity() # this will enable the spectral norm in the Conv class, here just need to add Identity
        else:
            raise NotImplementedError

    def forward(self, x):
        return self.blocks(x)

    def forward_multi_features(self, x):
        feature_maps = []
        for block in self.blocks:
            x = block(x)
            feature_maps.append(x)
        return x, feature_maps


class FourierEmbedder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config

    @staticmethod
    def create_single_fn(f_fn, freq):
        return lambda x: f_fn(x * freq)

    def get_embed_fns(self, embedding_type, include_input=True):
        if embedding_type == "nerf_fourier_encoding":
            max_freq_log2 = self.config["max_freq_log2"]
            num_freqs = self.config["num_freqs"]
            periodic_fns = [torch.sin, torch.cos]
            freq_bands = 2. ** torch.linspace(0., max_freq_log2, steps=num_freqs)
            out_dims = 0
            embed_fns = []
            if include_input:
                embed_fns.append(lambda x: x)
            for freq in freq_bands:
                for p_fn in periodic_fns:
                    embed_fns.append(self.create_single_fn(p_fn, freq))
                    out_dims += self.input_dim

            return embed_fns, out_dims

    def embed_batch_data(self, batch_inputs):
        # when having batch inputs, the input has the same shape across different data,
        # so embedding for single data is enough
        single_data = batch_inputs[0]
        single_embedding = self.embed_single_data(single_data)
        # tile across different data
        batch_shape = batch_inputs.shape
        return single_embedding.repeat([batch_shape[0], 1, 1, 1, 1]) # [B, H, W, D, out_dim=3 * num_fns]

    def forward(self, batch_inputs):
        return self.embed_batch_data(batch_inputs)


    def embed_single_data(self, inputs):
        """
        embedding the single data by positional encoding
        :param inputs: single torch tensor data
        :return:
        """
        input_shape = inputs.shape
        # create the coordinates
        coords = torch.meshgrid([torch.linspace(-1., 1., steps=input_shape[0]),
                                    torch.linspace(-1., 1., steps=input_shape[1]),
                                    torch.linspace(-1., 1., steps=input_shape[2])])
        # TODO: check the coordinates, maybe better representation exists!
        coords = torch.stack(coords, -1)
        # coords = coords.reshape([-1, 3]) # not reshaped, keep, [H, W, D, 3]
        # embedding the coordinates
        coords_embedded = torch.cat([fn(coords) for fn in self.embed_fns], -1) # [H, W, D, 3, num_fns]
        return coords_embedded.reshape([input_shape[0], input_shape[1], input_shape[2], -1])  # [H, W, D, out_dim=3 * num_fns]

    def forward(self, batch_inputs):
        return self.embed_batch_data(batch_inputs).detach() # detach to avoid gradient calculation, just in case, not needed from my view


class FeatureProcessor(nn.Module):
    def __init__(self, config):
        self.config = config
        self.feature_aggregation_type = config["FeatureAggregation"]
        self.point_aggregation_type = config["PointAggregation"]

    def forward(self, mae_feats, encoded_feats, coord_embedding):
        if self.point_aggregation_type == "Interpolation":
            point_level_shape = encoded_feats[0].shape[2:]  # B,C,H,W,D ->H,W,D
            # interpolate the encoded features to the same shape as the before down-sampled features
            if isinstance(mae_feats, list):
                aggregated_mae_feats = [F.interpolate(feat, size=point_level_shape, mode="trilinear", align_corners=True) for feat in mae_feats]
            elif isinstance(mae_feats, torch.Tensor):
                aggregated_mae_feats = F.interpolate(mae_feats, size=point_level_shape, mode="trilinear", align_corners=True)
            else:
                raise NotImplementedError
            aggregated_encoded_feats = [F.interpolate(feat, size=point_level_shape, mode="trilinear", align_corners=True) for feat in encoded_feats]
        else:
            raise NotImplementedError
        if self.feature_aggregation_type == "AllConcat":
            if isinstance(aggregated_mae_feats, list):
                aggregated_feats = aggregated_mae_feats + aggregated_encoded_feats
                # concat into a single tensor in the channel dim
                aggregated_feats = torch.cat(aggregated_feats, dim=1)
            elif isinstance(aggregated_mae_feats, torch.Tensor):
                aggregated_feats = torch.cat([aggregated_mae_feats] + aggregated_encoded_feats, dim=1)
            else:
                raise NotImplementedError
        else:
            raise NotImplementedError
        return aggregated_feats, coord_embedding


class SimpleConcatBottleNeck(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.feature_processor = FeatureProcessor(config["FeatureProcessor"])

    def forward(self, mae_feats, down_sample_feats, coord_embedding):
        aggregated_feats, coord_embedding = self.feature_processor(mae_feats, down_sample_feats, coord_embedding)
        # concat the coord embedding to the aggregated features
        aggregated_feats = torch.cat([coord_embedding, aggregated_feats], dim=1)
        return aggregated_feats, coord_embedding


def create_down_sampler(config):
    if config["type"] == "Conv3D":
        return ConvDownSample(config["Conv3D"])
    else:
        raise NotImplementedError

def create_bottle_neck(config):
    if config["type"] == "SimpleConcat":
        return SimpleConcatBottleNeck(config["BottleNeck"])
    else:
        raise NotImplementedError


def create_coord_embedder(config):
    if config["type"] == "FourierEmbedder":
        return FourierEmbedder(config["CoordEmbedder"])
    else:
        raise NotImplementedError

class TSVI3DEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.DownSample = create_down_sampler(config["DownSampling"])
        self.BottleNeck = create_bottle_neck(config["BottleNeck"])
        self.CoordEmbedder = create_coord_embedder(config["CoordEmbedder"])

    def forward(self, batch):
        coord_embedding = self.CoordEmbedder(batch["image_shape"])
        down_sample_feats = self.DownSample.forward_multi_features(batch)
        mae_feats = batch["mae_feats"]
        encoder_feats, coord_embedding = self.BottelNeck(mae_feats, down_sample_feats, coord_embedding)
        # todo: implement this function
        return encoder_feats, coord_embedding





