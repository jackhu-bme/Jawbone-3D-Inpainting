import torch.nn as nn
from .sampler import CombinedRandomSampler
from .encoder import TSVI3DEncoder
from .mlp import SimpleMLPDecoder

# 3d cnn encoder (including down-sampling and bottleneck)
def create_encoder(config):
    return TSVI3DEncoder(config)

# sampler (sample a sub-volume from the whole volume with their coordinate embeddings and features)
def create_sub_volume_sampler(config):
    if config["type"] == "CombinedRandomSampler":
        return CombinedRandomSampler(config["Sampler"])
    else:
        raise NotImplementedError


# parallel mlp decoder
def create_mlp_decoder(config):
    if config["type"] == "SimpleMLP":
        return SimpleMLPDecoder(config["SimpleMLP"])
    else:
        raise NotImplementedError


class TSVIGenerator(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.encoder = create_encoder(config["Encoder"])
        self.sampler = create_sub_volume_sampler(config["Sampler"])
        self.mlp_decoder = create_mlp_decoder(config["MLPDecoder"])

    def forward(self, batch):
        aggregated_feats = self.encoder.forward(batch)  # the encoder should give feats for each point after the bottleneck with point feature aggregation
        sampler_dict, sampled_feats = self.sampler.sample(aggregated_feats)
        out = self.mlp_decoder.forward(sampled_feats)
        return out, sampler_dict




