import torch.nn as nn

from .encoder import TSVI3DEncoder
from .sampler import CombinedRandomSampler, PseudoAllSampler
from .embedder import FourierEmbedder
from .mlp import SimpleMLP

# 3d cnn encoder (including down-sampling and bottleneck)
def create_encoder(config):
    return TSVI3DEncoder(config)

# sampler (sample a sub-volume from the whole volume with their coordinate embeddings and features)
def create_sub_volume_sampler(config):
    if config["type"] == "CombinedRandomSampler":
        return CombinedRandomSampler(config)
    elif config["type"] == "PseudoAllSampler":
        return PseudoAllSampler(config)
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
        sampler_dict = self.train_sampler.sample(batch["batch_shape"])
        out, sampler_dict, sampled_coord_embedding = self.forward_sub_batch(batch, sampler_dict)
        return out, sampler_dict, sampled_coord_embedding

    def forward_sub_batch(self, batch, sampler_dict):
        sampled_coord_embedding = self.embedder(batch["batch_shape"], sampler_dict, batch["device"])  # embed the sampled coordinates (get sampled range info from the sampled dict)
        sampled_aggregated_feats = self.encoder.forward(batch, sampled_coord_embedding, sampler_dict)  # the encoder should give feats for each point after the bottleneck with point feature aggregation (include the coordinate embeddings)
        out = self.mlp_decoder.forward(sampled_aggregated_feats)
        return out, sampler_dict, sampled_coord_embedding

    def forward_test(self, batch):
        num_sample_iterations = self.test_sampler.cal_sample_iterations(batch["batch_shape"])   # todo: implement this function
        out_list = []
        sampler_dict_list = []
        for i in range(num_sample_iterations):
            sampler_dict = self.test_sampler.sample_on_iter(batch["batch_shape"], iter=i)   # todo: implement this function
            out, sampler_dict, _ = self.forward_sub_batch(batch, sampler_dict) # todo: implement this function
            out_list.append(out)
            sampler_dict_list.append(sampler_dict)
        return out_list, sampler_dict_list




