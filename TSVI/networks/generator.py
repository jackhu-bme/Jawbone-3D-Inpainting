import torch.nn as nn
from .sampler import CombinedRandomSampler
from .encoder import TSVI3DEncoder

def create_pretrained_mae(config):
    pass


# 3d cnn encoder (including down-sampling and bottleneck)
def create_encoder(config):
    return TSVI3DEncoder(config)



# sampler (sample a sub-volume from the whole volume with their coordinate embeddings and features)
def create_sub_volume_sampler(config):
    if config["type"] == "CombinedRandomSampler":
        return CombinedRandomSampler(config["Sampler"])
    pass


# parallel mlp decoder
def create_mlp_decoder(config):
    pass




class TSVIGenerator(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.encoder = create_encoder(config["Encoder"])
        self.sampler = create_sub_volume_sampler(config["Sampler"])
        self.mlp_decoder = create_mlp_decoder(config["MLPDecoder"])

    def forward(self, batch):
        aggregated_feats = self.encoder.forward(batch)  # the encoder should give feats for each point after the bottleneck with point feature aggregation
        sample_region_index_dict, sampled_encoder_feats, sampled_embedding, sampled_mae_feats = self.sampler.sample(aggregated_feats)
        out = self.mlp_decoder.forward(sampled_encoder_feats, sampled_embedding, sampled_mae_feats)
        return out, sample_region_index_dict




