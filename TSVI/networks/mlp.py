import torch.nn as nn

class SimpleMLPDecoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.mlp = self.create_mlp()

    def create_mlp(self):
        in_channels = self.config["in_channels"]
        middle_channels = self.config["middle_channels"]
        layers = []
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
        linear_last = nn.Linear(middle_channels, self.config["out_channels"])
        # sigmoid
        if self.config["out_activation_type"] == "Sigmoid":
            layer_last = nn.Sequential(linear_last, nn.Sigmoid())
        elif self.config["out_activation_type"] == "none":
            layer_last = linear_last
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


    def forward_single_tensor(self, sampled_feats):
        B, C, H, W, D = sampled_feats.shape
        # transfer H, W, D to B dimension
        sampled_feats = sampled_feats.view(B, C, -1).permute((1, 2))  # [B, N, C]
        point_feats = sampled_feats.view(-1, C)  # [B * N, C]
        out = self.mlp(point_feats) # [B * N, C_out]
        out = out.view(B, -1, self.config["out_channels"]).permute((1, 2))  # [B, C_out, N]
        # transfer N to H, W, D dimension
        out = out.view(B, self.config["out_channels"], H, W, D)
        return out


    def create_activation_layer(self, activation_type):
        if activation_type == "ReLU":
            return nn.ReLU(True)
        elif activation_type == "LeakyReLU":
            return nn.LeakyReLU(0.2, True)
        else:
            raise NotImplementedError


    def create_norm_layer(self, norm_type, out_channels):
        if norm_type == "BatchNorm3d":
            return nn.BatchNorm3d(out_channels)
        else:
            raise NotImplementedError











