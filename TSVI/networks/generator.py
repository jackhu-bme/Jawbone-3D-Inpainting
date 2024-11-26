import torch.nn as nn
import torch

from .encoder import TSVI3DEncoder
from .sampler import CombinedRandomSampler, SliceSampler
from .embedder import FourierEmbedder
from .mlp import SimpleMLP, LteMLP, IterMLP, IterUncMLP, IdentityMLP
from tqdm import tqdm


from .modules import ResBlock, UpBlock, DownBlock, SN_Conv3d


def create_generator(config):
    if config["type"] == "TSVIGenerator":
        return TSVIGenerator(config)
    elif config["type"] == "UnetGenerator":
        return Generator(config)
    else:
        return NotImplementedError

# 3d cnn encoder (including down-sampling and bottleneck)
def create_encoder(config):
    return TSVI3DEncoder(config)

# sampler (sample a sub-volume from the whole volume with their coordinate embeddings and features)
def create_sub_volume_sampler(config):
    if config["type"] == "CombinedRandomSampler":
        return CombinedRandomSampler(config)
    elif config["type"] == "SliceSampler":
        return SliceSampler(config)
    else:
        raise NotImplementedError

# coord embedder, which only embed the sampled coordinates
def create_coord_embedder(config):
    if config["type"] == "FourierEmbedder":
        return FourierEmbedder(config)
    else:
        raise NotImplementedError



# parallel mlp decoder
def create_mlp_decoder(config):
    if config["type"] == "SimpleMLP":
        return SimpleMLP(config)
    elif config["type"] == "LteMLP":
        return LteMLP(config)
    elif config["type"] == "IdentityMLP":
        return IdentityMLP()
    elif config["type"] == "IterMLP":
        return IterMLP(config)
    elif config["type"] == "IterUncMLP":
        return IterUncMLP(config)
    else:
        raise NotImplementedError


class TSVIGenerator(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.train_sampler = create_sub_volume_sampler(config["Sampler"]["training"])
        self.test_sampler = create_sub_volume_sampler(config["Sampler"]["testing"])
        self.embedder = create_coord_embedder(config["CoordEmbedder"])
        self.encoder = create_encoder(config["Encoder"])
        self.mlp_decoder = create_mlp_decoder(config["MLPDecoder"])

    def forward(self, batch):
        # this is only used in _sample function when training, and is slow
        sampler_dict = self.train_sampler.sample(batch["batch_shape"])
        out, sampler_dict, sampled_coord_embedding = self.forward_sub_batch(batch, sampler_dict)
        return out, sampler_dict, sampled_coord_embedding

    def forward_sub_batch(self, batch, sampler_dict, to_cpu=False):
        sampled_coord_embedding = self.embedder(batch["batch_shape"], sampler_dict, batch["device"])  # embed the sampled coordinates (get sampled range info from the sampled dict)
        sampled_aggregated_feats = self.encoder.forward(batch, sampled_coord_embedding, sampler_dict)  # the encoder should give feats for each point after the bottleneck with point feature aggregation (include the coordinate embeddings)
        out = self.mlp_decoder.forward(sampled_aggregated_feats)
        if to_cpu:
            out = out[0].cpu()
            torch.cuda.empty_cache()
            return out
        else:
            return out, sampler_dict, sampled_coord_embedding

    def forward_fast(self, batch):
        sampled_coord_embedding = batch["sampled_coord_embeddings"]
        sampler_dict = batch["sampler_dict"]
        sampled_aggregated_feats = self.encoder.forward(batch, sampled_coord_embedding, sampler_dict)
        out = self.mlp_decoder.forward(sampled_aggregated_feats)
        return out

    def forward_test(self, batch):
        B, C, H, W, D = batch["batch_shape"]
        sampler_dict_list = self.test_sampler.create_sampler_dict_list(batch["batch_shape"])
        out_list = []
        for sampler_dict in tqdm(sampler_dict_list):
            out = self.forward_sub_batch(batch, sampler_dict, to_cpu=True)
            out_list.append(out)
        # combine elements in out_list, now only support splitting on the H dim, so concat on the H dim
        out = torch.cat(out_list, dim=2)
        assert out.shape[2:] == (H, W, D), f"the shape of the output is not correct when testing, the shape is {out.shape[2:]}, but the target shape is {(H, W, D)}"
        # todo: empty the cache of the encoder
        self.encoder.empty_cache()
        return out


class Generator(nn.Module):
    def __init__(self, config, ngf = 6, n_res_blocks = 1, channel_multipliers = [1,2,4,8,16], use_spectral_norm = True):
        super().__init__()

        self.train_sampler = create_sub_volume_sampler(config["Sampler"]["training"])
        self.test_sampler = create_sub_volume_sampler(config["Sampler"]["testing"])
        self.embedder = create_coord_embedder(config["CoordEmbedder"])
        self.mlp_decoder = create_mlp_decoder(config["MLPDecoder"])

        # Number of channels at each resolution level
        channels_list = [ngf * m for m in channel_multipliers]
        levels = len(channel_multipliers)  # number of levels

        # First 3×3 convolution
        if use_spectral_norm:
            self.in_proj = SN_Conv3d(1, channels_list[0], 3, padding=1)
        else:
            self.in_proj = nn.Conv3d(1, channels_list[0], 3, padding=1)

        # Encoder of the U-Net
        encoder_block_channels = []
        channels = channels_list[0]

        self.encoder_blocks = nn.ModuleList()
        for i in range(levels):
            for j in range(n_res_blocks):
                enc_layers = []
                # Before residual block, downsample at all scales except for the first one
                if i != 0 and j == 0:
                    enc_layers.append(DownBlock(channels, channels, use_spectral_norm=use_spectral_norm))
                # Add residual block: [previous channels --> current channels]
                enc_layers.append(ResBlock(channels, channels_list[i], use_spectral_norm=use_spectral_norm))
                channels = channels_list[i]
                # Add them to the encoder of the U-Net
                self.encoder_blocks.append(nn.Sequential(*enc_layers))
                # Keep track of the channel number of the output
                encoder_block_channels.append(channels)

        # The middle of the U-Net
        self.middle_block = nn.Sequential(
            ResBlock(channels, channels, use_spectral_norm=True),
            # ResBlock(channels, channels, use_spectral_norm=True),
        )

        # Decoder of the U-Net
        self.decoder_blocks = nn.ModuleList()
        for i in reversed(range(levels)):  # levels in reverse order
            for j in range(n_res_blocks):
                # Add residual block: [previous channels + skip connections --> current channels]
                dec_layers = [ResBlock(channels + encoder_block_channels.pop(), channels_list[i], use_spectral_norm=use_spectral_norm)]
                channels = channels_list[i]
                # After last residual block, up-sample at all levels except for the first one
                if i != 0 and j == n_res_blocks - 1:
                    dec_layers.append(UpBlock(channels, channels, use_spectral_norm=use_spectral_norm))
                # Add them to the decoder of the U-Net
                self.decoder_blocks.append(nn.Sequential(*dec_layers))

        # Final 3×3 convolution
        if use_spectral_norm:
            self.out_proj = nn.Sequential(
                SN_Conv3d(channels, 1, 3, padding=1),
                nn.Tanh(),
            )
        else:
            self.out_proj = nn.Sequential(
                nn.Conv3d(channels, 1, 3, padding=1),
                nn.Tanh(),
            )

    def forward_simple(self, x, sampler_dict):
        """
        :param x: is the input feature map with shape `[batch_size, in_channels, depth, height, width]`
        """
        # First 3×3 convolution
        if isinstance(x, dict):
            x = x["masked_image"]
        x = self.in_proj(x)

        # Encoder of the U-Net
        x_input_block = []  # To store the encoder outputs for skip connections
        for module in self.encoder_blocks:
            x = module(x)
            x_input_block.append(x)

        # Middle of the U-Net
        x = self.middle_block(x)

        # Decoder of the U-Net
        for module in self.decoder_blocks:
            x = torch.cat([x, x_input_block.pop()], dim=1)
            x = module(x)

        # Final normalization and 3×3 convolution
        # return [self.out_proj(x), ] * 3
        out = self.out_proj(x)
        sampler = sampler_dict["sampler_obj"]
        sampled_aggregated_feats = sampler.sample_by_dict(out, sampler_dict)
        return sampled_aggregated_feats

    def forward(self, batch):
        # this is only used in _sample function when training, and is slow
        sampler_dict = self.train_sampler.sample(batch["batch_shape"])
        out, sampler_dict, sampled_coord_embedding = self.forward_sub_batch(batch, sampler_dict)
        return out, sampler_dict, sampled_coord_embedding

    def forward_sub_batch(self, batch, sampler_dict, to_cpu=False):
        sampled_coord_embedding = self.embedder(batch["batch_shape"], sampler_dict, batch[
            "device"])  # embed the sampled coordinates (get sampled range info from the sampled dict)
        sampled_aggregated_feats = self.forward_simple(batch, sampler_dict)  # the encoder should give feats for each point after the bottleneck with point feature aggregation (include the coordinate embeddings)
        out = self.mlp_decoder.forward(sampled_aggregated_feats)
        if to_cpu:
            out = out[0].cpu()
            torch.cuda.empty_cache()
            return out
        else:
            return out, sampler_dict, sampled_coord_embedding

    def forward_fast(self, batch):
        sampled_coord_embedding = batch["sampled_coord_embeddings"]
        sampler_dict = batch["sampler_dict"]
        sampled_aggregated_feats = self.forward_simple(batch, sampler_dict)
        out = self.mlp_decoder.forward(sampled_aggregated_feats)
        return out

    def forward_test(self, batch):
        B, C, H, W, D = batch["batch_shape"]
        sampler_dict_list = self.test_sampler.create_sampler_dict_list(batch["batch_shape"])
        out_list = []
        for sampler_dict in tqdm(sampler_dict_list):
            out = self.forward_sub_batch(batch, sampler_dict, to_cpu=True)
            out_list.append(out)
        # combine elements in out_list, now only support splitting on the H dim, so concat on the H dim
        out = torch.cat(out_list, dim=2)
        assert out.shape[2:] == (H, W,
                                 D), f"the shape of the output is not correct when testing, the shape is {out.shape[2:]}, but the target shape is {(H, W, D)}"
        # todo: empty the cache of the encoder
        # self.encoder.empty_cache()
        return out
