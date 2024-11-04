import torch.nn as nn
import torch

from .encoder import TSVI3DEncoder
from .sampler import CombinedRandomSampler, SliceSampler
from .embedder import FourierEmbedder
from .mlp import SimpleMLP, LteMLP, IterMLP, IterUncMLP, IdentityMLP
from tqdm import tqdm


def create_generator(config):
    if config["type"] == "TSVIGenerator":
        return TSVIGenerator(config)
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





