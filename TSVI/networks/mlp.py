import torch.nn as nn
import torch
from tqdm import tqdm
import numpy as np

import torch.nn.functional as F


class SimpleMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.mlp = self.create_mlp(config)

    def create_mlp(self, config):
        in_channels = config["in_channels"]
        middle_channels = config["middle_channels"]
        layers = []
        # pre-norm the input features
        if config.get("norm_feats", False):
            layers.append(self.create_norm_layer(config["norm_type"], in_channels))
        # first layer
        layer_0 = nn.Sequential(
            nn.Linear(in_channels, middle_channels),
            self.create_norm_layer(config["norm_type"], middle_channels),
            self.create_activation_layer(config["activation_type"])
        )
        layers.append(layer_0)
        # latter layers
        for i in range(config["num_layers"] - 2):
            layer = nn.Sequential(
                nn.Linear(middle_channels, middle_channels),
                self.create_norm_layer(config["norm_type"], middle_channels),
                self.create_activation_layer(config["activation_type"])
            )
            layers.append(layer)
        # last layer, no norm layer
        linear_last = nn.Linear(middle_channels, config["num_outs"])
        # sigmoid
        if config["out_activation_type"] == "Sigmoid":
            layer_last = nn.Sequential(linear_last, nn.Sigmoid())
        elif config["out_activation_type"] == "none":
            layer_last = linear_last
        elif config["out_activation_type"] == "LeakyReLU":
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
        elif activation_type == "Sigmoid":
            return nn.Sigmoid()
        else:
            raise NotImplementedError


    def create_norm_layer(self, norm_type, num_outs):
        if norm_type == "BatchNorm":
            return nn.BatchNorm1d(num_outs)
        else:
            raise NotImplementedError

class IdentityMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.num_outs = 1

    @staticmethod
    def forward(sampled_feats):
        return sampled_feats


class IterMLP(SimpleMLP):
    def __init__(self, config):
        super().__init__(config)
        self.config = config
        self.mlp = self.create_mlp(config)
        self.batch_point_num = config["batch_point_num"]

    def forward_single_tensor(self, sampled_feats):
        B, C, H, W, D = sampled_feats.shape
        # transfer H, W, D to B dimension
        sampled_feats = sampled_feats.view(B, C, -1).permute((0, 2, 1))  # [B, N, C]
        point_feats = sampled_feats.reshape(-1, C)  # [B * N, C]
        out = self.forward_iter(point_feats) # [B * N, C_out]
        out = out.view(B, -1, self.config["num_outs"]).permute((0, 2, 1))  # [B, C_out, N]
        # transfer N to H, W, D dimension
        out = out.view(B, self.config["num_outs"], H, W, D)
        return out

    def forward_iter(self, point_feats):
        n_iters = int(np.ceil(point_feats.shape[0] / self.batch_point_num))
        result_list = []
        for i in range(n_iters):
            start_idx = i * self.batch_point_num
            end_idx = min((i + 1) * self.batch_point_num, point_feats.shape[0])
            result_list.append(self.forward_single_iter(point_feats[start_idx:end_idx]))
        return torch.cat(result_list, dim=0)

    def forward_single_iter(self, point_feats):
        out = self.mlp(point_feats)
        return out


class IterUncMLP(SimpleMLP):
    def __init__(self, config):
        super().__init__(config)
        self.config = config
        self.mlp = self.create_mlp(config)
        self.batch_point_num = config["batch_point_num"]
        self.add_unc = True  # tag to indicate the output has uncertainty
        self.unc_layer = self.create_unc_layer(config)

    def create_unc_layer(self, config):
        # only a layer of norm and activation
        act_layer = self.create_activation_layer(config["unc_activation_type"])
        norm_layer = self.create_norm_layer(config["unc_norm_type"], 1)
        return nn.Sequential(norm_layer, act_layer)


    def forward_single_tensor(self, sampled_feats):
        B, C, H, W, D = sampled_feats.shape
        # transfer H, W, D to B dimension
        sampled_feats = sampled_feats.view(B, C, -1).permute((0, 2, 1))  # [B, N, C]
        point_feats = sampled_feats.reshape(-1, C)  # [B * N, C]
        out = self.forward_iter(point_feats) # [B * N, C_out]
        out = out.view(B, -1, self.config["num_outs"]).permute((0, 2, 1))  # [B, C_out, N]
        if self.config["num_outs"] >= 2:
            pred, unc = out.split([self.config["num_outs"] - 1, 1], dim=1)
            unc = self.unc_layer(unc)
            # concat back to get the final output
            out = torch.cat([pred, unc], dim=1)
        # transfer N to H, W, D dimension
        out = out.view(B, self.config["num_outs"], H, W, D)
        return out
        # # split on the C dimension to get the out and unc
        # out, unc = out.split([self.config["num_outs"] - 1, 1], dim=1)
        # return out, unc

    def forward_iter(self, point_feats):
        n_iters = int(np.ceil(point_feats.shape[0] / self.batch_point_num))
        result_list = []
        for i in range(n_iters):
            start_idx = i * self.batch_point_num
            end_idx = min((i + 1) * self.batch_point_num, point_feats.shape[0])
            result_list.append(self.forward_single_iter(point_feats[start_idx:end_idx]))
        return torch.cat(result_list, dim=0)

    def forward_single_iter(self, point_feats):
        out = self.mlp(point_feats)
        return out





class LteMLP(SimpleMLP):
    def __init__(self, config):
        nn.Module.__init__(self)    # avoid the init of SimpleMLP
        self.config = config
        self.mlp = self.create_mlp(config["mlp"])
        self.A_net = self.create_linear(config["A_net"])
        self.f_net = self.create_linear(config["f_net"])
        self.low_freq_net = self.create_linear(config["low_freq_net"])
        phase_config = config.get("phase", None)
        self.phase = self.create_phase(phase_config)
        self.clip_phase = phase_config.get("clip_phase", False) if phase_config is not None else False
        self.batch_point_num = config.get("batch_point_num", 100000)


    @staticmethod
    def create_linear(config):
        return nn.Linear(config["in_channels"], config["out_channels"], bias=config["bias"])

    @staticmethod
    def create_phase(config):
        if config is not None and config["use_phase"]:
            return nn.Parameter(torch.Tensor(config["in_channels"]))
        else:
            return None



    def forward(self, sampled_feats_tuple):
        # aggregated_mae_feats_multi_views: a list of 3, each is a tensor with shape [B, C=256 * 27, H, W, D], the trilinear upsample results, low-frequency features
        # sampled_feats_list, a list of 8, and each element is a list of 3, each is a tensor with shape [B, C=256 * 27, H, W, D], the original features of eight nearest points
        # sampled_delta_list, a list of 8, and each element is a list of 3, each is a tensor with shape [B, 3, H, W, D], the delta of eight nearest points, follow the order of z, y, x
        aggregated_mae_feats_multi_views, sampled_feats_list, sampled_delta_list = sampled_feats_tuple
        areas_list = [[], [], []]
        weighted_out_list = []
        for i, (sampled_feats, sampled_deltas) in enumerate(zip(sampled_feats_list, sampled_delta_list)):
            for j, (sampled_feat, sampled_delta) in enumerate(zip(sampled_feats, sampled_deltas)):
                # first, calculate the area of each triangle
                area = torch.abs(sampled_delta[:, 0] * sampled_delta[:, 1] * sampled_delta[:, 2])
                areas_list[j].append(area)
        areas_list = [list(reversed(areas)) for areas in areas_list]
        area_sum_list = [sum(areas) for areas in areas_list]
        for i, (sampled_feats, sampled_deltas, areas, area_sum) in enumerate(zip(sampled_feats_list, sampled_delta_list, areas_list, area_sum_list)):
            weighted_out_sub_list = []
            for j, (sampled_feat, sampled_delta, area) in enumerate(zip(sampled_feats, sampled_deltas, areas)):
                B, C, H, W, D = sampled_feat.shape
                sampled_feat = sampled_feat.permute((0, 2, 3, 4, 1)).reshape(-1, C)
                A = self.A_net(sampled_feat).reshape(B, H, W, D, -1).permute((0, 4, 1, 2, 3))    # [B, 256, H, W, D]
                f = self.f_net(sampled_feat).reshape(B, H, W, D, -1).permute((0, 4, 1, 2, 3))    # [B, 384, H, W, D]
                B, C, H, W, D = f.shape
                f = torch.stack(f.split(3, dim=1), dim=2)  # [B, 3, 128, H, W, D]
                f = f.permute(0, 3, 4, 5, 2, 1).view(-1, 1, C//3, 3) # [B * H * W * D, 1, 128, 3]
                sampled_delta = sampled_delta.permute(0, 2, 3, 4, 1).view(-1, 3).unsqueeze(1).unsqueeze(-1)  # [B * H * W * D, 1, 3, 1]
                x = torch.matmul(f, sampled_delta).squeeze(-1).squeeze(1) # [B * H * W * D, 128]
                x = x.contiguous().view(B, H, W, D, -1).permute(0, 4, 1, 2, 3)  # [B, 128, H, W, D]
                if self.phase:
                    if self.clip_phase:
                        phase = (F.tanh(self.phase) * 2 * np.pi).unsqueeze(0).unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
                    else:
                        phase = self.phase.unsqueeze(0).unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
                    sin_x, cos_x = torch.sin(np.pi * x + phase), torch.cos(np.pi * x + phase)
                else:
                    sin_x, cos_x = torch.sin(np.pi * x), torch.cos(np.pi * x)
                inp = torch.cat([sin_x, cos_x], dim=1) * A # input signal to mlp, [B, 256, H, W, D] as input
                out = self.forward_single_tensor(inp)
                weighted_out_sub_list.append(area * out / area_sum)
                # empty the memory
                # del A, f, x, sin_x, cos_x, inp, out, area
                torch.cuda.empty_cache()
            weighted_out_list.append(sum(weighted_out_sub_list))
        del sampled_feats_list, sampled_delta_list
        final_out_list = []
        for mae_feats, weighted_out in zip(aggregated_mae_feats_multi_views, weighted_out_list):
            B, C, H, W, D = mae_feats.shape
            mae_feats = mae_feats.permute((0, 2, 3, 4, 1)).reshape(-1, C)
            low_freq = self.low_freq_net(mae_feats).reshape(B, H, W, D, -1).permute((0, 4, 1, 2, 3))
            final_out = weighted_out + self.forward_single_tensor(low_freq)
            final_out_list.append(final_out)
            # del mae_feats, low_freq, final_out
            # torch.cuda.empty_cache()
        return final_out_list

    def forward_high_freq_simple(self, sampled_feats_A, sampled_feats_f, sampled_deltas, areas, area_sum_list):
        # input a list of 3 ( one element set within a list of 8), represent one bias (nearest point) result
        weighted_out_sub_list = []
        for sampled_feat_A, sampled_feat_f, sampled_delta, area, area_sum in zip(sampled_feats_A, sampled_feats_f, sampled_deltas, areas, area_sum_list):
            B, C, H, W, D = sampled_feat_A.shape
            sampled_feat_A = sampled_feat_A.permute((0, 2, 3, 4, 1)).reshape(-1, C)
            B, C, H, W, D = sampled_feat_f.shape
            sampled_feat_f = sampled_feat_f.permute((0, 2, 3, 4, 1)).reshape(-1, C)
            A = self.A_net(sampled_feat_A).reshape(B, H, W, D, -1).permute((0, 4, 1, 2, 3))  # [B, 256, H, W, D]
            f = self.f_net(sampled_feat_f).reshape(B, H, W, D, -1).permute((0, 4, 1, 2, 3))  # [B, 384, H, W, D]
            B, C, H, W, D = f.shape
            f = torch.stack(f.split(3, dim=1), dim=2)  # [B, 3, 128, H, W, D]
            f = f.permute(0, 3, 4, 5, 2, 1).view(-1, 1, C // 3, 3)  # [B * H * W * D, 1, 128, 3]
            sampled_delta = sampled_delta.permute(0, 2, 3, 4, 1).view(-1, 3).unsqueeze(1).unsqueeze(
                -1)  # [B * H * W * D, 1, 3, 1]
            x = torch.matmul(f, sampled_delta).squeeze(-1).squeeze(1)  # [B * H * W * D, 128]
            x = x.contiguous().view(B, H, W, D, -1).permute(0, 4, 1, 2, 3)  # [B, 128, H, W, D]
            if self.phase is not None:
                if self.clip_phase:
                    phase = (F.tanh(self.phase) * 2 * np.pi).unsqueeze(0).unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
                else:
                    phase = self.phase.unsqueeze(0).unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
                sin_x, cos_x = torch.sin(np.pi * x + phase), torch.cos(np.pi * x + phase)
            else:
                sin_x, cos_x = torch.sin(np.pi * x), torch.cos(np.pi * x)
            inp = torch.cat([sin_x, cos_x], dim=1) * A  # input signal to mlp, [B, 256, H, W, D] as input
            out = self.forward_single_tensor(inp)
            weighted_out_sub_list.append(area * out / area_sum)
        return weighted_out_sub_list


    def forward_low_freq_simple(self, mae_feats):
        B, C, H, W, D = mae_feats.shape
        mae_feats = mae_feats.permute((0, 2, 3, 4, 1)).reshape(-1, C)
        low_freq= self.low_freq_net(mae_feats).reshape(B, H, W, D, -1).permute((0, 4, 1, 2, 3))
        low_freq_out = self.forward_single_tensor(low_freq)
        return low_freq_out

    def forward_single_iter(self, point_feats):
        out = self.mlp(point_feats)
        return out

    def forward_iter(self, point_feats):
        n_iters = int(np.ceil(point_feats.shape[0] / self.batch_point_num))
        result_list = []
        for i in range(n_iters):
            start_idx = i * self.batch_point_num
            end_idx = min((i + 1) * self.batch_point_num, point_feats.shape[0])
            result_list.append(self.forward_single_iter(point_feats[start_idx:end_idx]))
        return torch.cat(result_list, dim=0)

    def forward_single_tensor(self, sampled_feats):
        B, C, H, W, D = sampled_feats.shape
        # transfer H, W, D to B dimension
        sampled_feats = sampled_feats.view(B, C, -1).permute((0, 2, 1))  # [B, N, C]
        point_feats = sampled_feats.reshape(-1, C)  # [B * N, C]
        out = self.forward_iter(point_feats)  # [B * N, C_out]
        out = out.view(B, -1, self.config["num_outs"]).permute((0, 2, 1))  # [B, C_out, N]
        if self.config["num_outs"] >= 2:
            pred, unc = out.split([self.config["num_outs"] - 1, 1], dim=1)
            unc = self.unc_layer(unc)
            # concat back to get the final output
            out = torch.cat([pred, unc], dim=1)
        # transfer N to H, W, D dimension
        out = out.view(B, self.config["num_outs"], H, W, D)
        return out


class FourierEmbedder:
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.embed_fns = self.get_embed_fns()

    @staticmethod
    def create_single_fn(f_fn, freq):
        return lambda x: f_fn(x * freq)

    def get_embed_fns(self, include_input=True):
        max_freq_log2 = self.config["max_freq_log2"]
        num_freqs = self.config["num_freqs"]
        periodic_fns = [torch.sin, torch.cos]
        freq_bands = 2. ** torch.linspace(0., max_freq_log2, steps=num_freqs)
        embed_fns = []
        if include_input:
            embed_fns.append(lambda x: x)
        for freq in freq_bands:
            for p_fn in periodic_fns:
                embed_fns.append(self.create_single_fn(p_fn, freq))

        return embed_fns

    def embed_rel_coords(self, rel_coords):
        return torch.cat([fn(rel_coords) for fn in self.embed_fns], dim=1)



class LiifMLP(SimpleMLP):
    def __init__(self, config):
        nn.Module.__init__(self)    # avoid the init of SimpleMLP
        self.config = config
        self.mlp = self.create_mlp(config["mlp"])
        self.embedder = FourierEmbedder(config["mlp"]["embedder"])
        self.batch_point_num = config.get("batch_point_num", 100000)


    @staticmethod
    def create_linear(config):
        return nn.Linear(config["in_channels"], config["out_channels"], bias=config["bias"])

    def forward_single_iter(self, point_feats):
        out = self.mlp(point_feats)
        return out

    def forward_iter(self, point_feats):
        n_iters = int(np.ceil(point_feats.shape[0] / self.batch_point_num))
        result_list = []
        for i in range(n_iters):
            start_idx = i * self.batch_point_num
            end_idx = min((i + 1) * self.batch_point_num, point_feats.shape[0])
            result_list.append(self.forward_single_iter(point_feats[start_idx:end_idx]))
        return torch.cat(result_list, dim=0)

    def forward_single_tensor(self, sampled_feats):
        B, C, H, W, D = sampled_feats.shape
        # transfer H, W, D to B dimension
        sampled_feats = sampled_feats.view(B, C, -1).permute((0, 2, 1))  # [B, N, C]
        point_feats = sampled_feats.reshape(-1, C)  # [B * N, C]
        out = self.forward_iter(point_feats)  # [B * N, C_out]
        out = out.view(B, -1, self.config["num_outs"]).permute((0, 2, 1))  # [B, C_out, N]
        if self.config["num_outs"] >= 2:
            pred, unc = out.split([self.config["num_outs"] - 1, 1], dim=1)
            unc = self.unc_layer(unc)
            # concat back to get the final output
            out = torch.cat([pred, unc], dim=1)
        # transfer N to H, W, D dimension
        out = out.view(B, self.config["num_outs"], H, W, D)
        return out

    def forward_high_freq_simple(self, sampled_feats, sampled_deltas, areas, area_sum_list):
        # input a list of 3 ( one element set within a list of 8), represent one bias (nearest point) result
        weighted_out_sub_list = []
        for sampled_feat, sampled_delta, area, area_sum in zip(sampled_feats, sampled_deltas, areas, area_sum_list):
            embedded_deltas = self.embedder.embed_rel_coords(sampled_delta)
            inp = torch.cat([sampled_feat, embedded_deltas], dim=1)
            out = self.forward_single_tensor(inp)
            weighted_out_sub_list.append(area * out / area_sum)
        return weighted_out_sub_list


    def forward_low_freq_simple(self, sampled_feat, sampled_delta):
        embedded_deltas = self.embedder.embed_rel_coords(sampled_delta)
        inp = torch.cat([sampled_feat, embedded_deltas], dim=1)
        low_freq_out = self.forward_single_tensor(inp)
        return low_freq_out
