import torch.nn as nn
from tqdm import tqdm
import numpy as np


class SimpleMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.norm_feats = self.config.get("norm_feats", False)
        self.mlp = self.create_mlp()

    def create_mlp(self):
        in_channels = self.config["in_channels"]
        middle_channels = self.config["middle_channels"]
        layers = []
        # pre-norm the input features
        if self.norm_feats:
            layers.append(self.create_norm_layer(self.config["norm_type"], in_channels))
        # first layer
        layer_0 = nn.Sequential(
            nn.Linear(in_channels, middle_channels),
            self.create_norm_layer(self.config["norm_type"], middle_channels),
            self.create_activation_layer(self.config["activation_type"])
        )
        layers.append(layer_0)
        # latter layers
        for i in range(self.config["num_layers"] - 2):
            layer = nn.Sequential(
                nn.Linear(middle_channels, middle_channels),
                self.create_norm_layer(self.config["norm_type"], middle_channels),
                self.create_activation_layer(self.config["activation_type"])
            )
            layers.append(layer)
        # last layer, no norm layer
        linear_last = nn.Linear(middle_channels, self.config["num_outs"])
        # sigmoid
        if self.config["out_activation_type"] == "Sigmoid":
            layer_last = nn.Sequential(linear_last, nn.Sigmoid())
        elif self.config["out_activation_type"] == "none":
            layer_last = linear_last
        elif self.config["out_activation_type"] == "LeakyReLU":
            layer_last = nn.Sequential(linear_last, nn.LeakyReLU(0.2, True))
        else:
            raise NotImplementedError
        layers.append(layer_last)

        return nn.Sequential(*layers)

    def forward(self, sampled_feats):
        # 2 situations: 1. sampled_feats is a list of tensors, 2. sampled_feats is a tensor, then duplicate in the end to gen 3 view results
        if isinstance(sampled_feats, list):
            out_list = []
            for sampled_feat in sampled_feats:
                out = self.forward_single_tensor(sampled_feat)
                out_list.append(out)
            return out_list
        elif isinstance(sampled_feats, torch.Tensor):
            return [self.forward_single_tensor(sampled_feats),] * 3
        else:
            raise NotImplementedError

    # todo: finish this function with embedder, and check whether the memory of already test_finished batch will be released when debugging run_time
    def forward_test_with_embedder(self, sampled_feats, embedder):
        # only one situation: sampled_feats is [tensor,] with only one tensor
        assert isinstance(sampled_feats, list) and len(sampled_feats) == 1
        # when testing, the tensor has shape [B, C, H, W, D] and the H*W*D is extremely huge
        # first convert to shape [B, C, N] -> [B, N, C] -> [B * N, C] then forward
        # so we need to split the tensor into several parts and then forward
        # for each part, has shape of [test_batch_size, C]
        B, C, H, W, D = sampled_feats[0].shape
        sampled_feats = sampled_feats[0].view(B, C, -1).permute((0, 2, 1))  # [B, N, C]
        sampled_feats = sampled_feats.view(-1, C)  # [B * N, C]
        out_tmp_list = []
        print(f"start testing with batch size {self.test_batch_size}, total {sampled_feats.shape[0]} points")
        for i in tqdm(range(0, sampled_feats.shape[0], self.test_batch_size)):
            out_tmp = self.mlp(sampled_feats[i:i + self.test_batch_size])
            out_tmp_list.append(out_tmp)
            # todo: check if empty cache of pytorch is necessary
        out = torch.cat(out_tmp_list, dim=0)
        out = out.view(B, -1, self.config["num_outs"]).permute((0, 2, 1))  # [B, C_out, N]
        out = out.view(B, self.config["num_outs"], H, W, D)
        return out

    def forward_single_tensor(self, sampled_feats):
        B, C, H, W, D = sampled_feats.shape
        # transfer H, W, D to B dimension
        sampled_feats = sampled_feats.view(B, C, -1).permute((0, 2, 1))  # [B, N, C]
        point_feats = sampled_feats.reshape(-1, C)  # [B * N, C]
        out = self.mlp(point_feats) # [B * N, C_out]
        out = out.view(B, -1, self.config["num_outs"]).permute((0, 2, 1))  # [B, C_out, N]
        # transfer N to H, W, D dimension
        out = out.view(B, self.config["num_outs"], H, W, D)
        return out


    def create_activation_layer(self, activation_type):
        if activation_type == "ReLU":
            return nn.ReLU(True)
        elif activation_type == "LeakyReLU":
            return nn.LeakyReLU(0.2, True)
        else:
            raise NotImplementedError


    def create_norm_layer(self, norm_type, num_outs):
        if norm_type == "BatchNorm":
            return nn.BatchNorm1d(num_outs)
        else:
            raise NotImplementedError

