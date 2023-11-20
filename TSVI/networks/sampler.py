import torch.nn as nn
import numpy as np
import torch

import warnings


class SliceSampler(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        # n_layers_each_view: [ 3, 3, 3 ] for each corresponding dim, [H, W, D]
        self.n_layers_each_view = config["n_layers_each_view"]

    def sample(self, feats):
        # feats: [B, C, H, W, D]
        # randomly sample N slice from each view, combined into a list, [axial_slice_tensor, coronal_slice_tensor, sagittal_slice_tensor]
        # each slice tensor has shape [B, C, n_layers_each_view[i], h, w]
        B, C, H, W, D = feats.shape
        random_axial_indexes = torch.randint(0, H, (B, self.n_layers_each_view[0]))
        random_coronal_indexes = torch.randint(0, W, (B, self.n_layers_each_view[1]))
        random_sagittal_indexes = torch.randint(0, D, (B, self.n_layers_each_view[2]))
        # use torch.gather to collect the corresponding slices
        axial_slice_tensor = torch.gather(feats, 2,
                                       random_axial_indexes.view(1, 1, self.n_layers_each_view[0], 1, 1).expand(B, C, self.n_layers_each_view[0], W, D))
        coronal_slice_tensor = torch.gather(feats, 3,
                                        random_coronal_indexes.view(1, 1, 1, self.n_layers_each_view[1], 1).expand(B, C, H, self.n_layers_each_view[1], D))
        sagittal_slice_tensor = torch.gather(feats, 4,
                                            random_sagittal_indexes.view(1, 1, 1, 1, self.n_layers_each_view[2]).expand(B, C, H, W, self.n_layers_each_view[2]))
        # generate the sampler dict
        sampler_dict = {"type": "SliceSampler", "axial_indexes": random_axial_indexes,
                        "coronal_indexes": random_coronal_indexes, "sagittal_indexes": random_sagittal_indexes, "image_shape": [H, W, D]}
        return sampler_dict, [axial_slice_tensor, coronal_slice_tensor, sagittal_slice_tensor]

    @staticmethod
    def sample_by_dict(images, sampler_dict):
        # images: [B, C, H, W, D]
        # sampler_dict: {"type": "SliceSampler", "axial_indexes": random_axial_indexes,
        #                     "coronal_indexes": random_coronal_indexes, "sagittal_indexes": random_sagittal_indexes}
        B, C, H, W, D = images.shape
        assert sampler_dict["type"] == "SliceSampler"
        assert sampler_dict["image_shape"] == [H, W, D]
        random_axial_indexes, H_n = sampler_dict["axial_indexes"], len(sampler_dict["axial_indexes"])
        random_coronal_indexes, W_n = sampler_dict["coronal_indexes"], len(sampler_dict["coronal_indexes"])
        random_sagittal_indexes, D_n = sampler_dict["sagittal_indexes"], len(sampler_dict["sagittal_indexes"])
        axial_slice_tensor = torch.gather(images, 2,
                                          random_axial_indexes.view(1, 1, H_n, 1, 1).expand(B, C, H_n, W, D))
        coronal_slice_tensor = torch.gather(images, 3,
                                            random_coronal_indexes.view(1, 1, 1, W_n, 1).expand(B, C, H, W_n, D))
        sagittal_slice_tensor = torch.gather(images, 4,
                                                random_sagittal_indexes.view(1, 1, 1, 1, D_n).expand(B, C, H, W, D_n))
        return [axial_slice_tensor, coronal_slice_tensor, sagittal_slice_tensor]


class Patch3DSampler(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.patch_size = config["patch_size"]
        self.patch_num = config["patch_num"]

    @staticmethod
    def patch_sampling(input_tensor, patch_size, random=True, start_h=None, start_w=None, start_d=None):
        # input_tensor 大小为 (B, C, H, W, D)，patch_size 为 (P, P, P)
        B, C, H, W, D = input_tensor.size()
        assert patch_size[0] == patch_size[1] == patch_size[2]
        assert H > patch_size[0] and W > patch_size[1] and D > patch_size[2]
        H_p, W_p, D_p = patch_size

        if random:
            # randomly generate the start point of sampling
            start_h = torch.randint(0, H - H_p + 1, (B,))
            start_w = torch.randint(0, W - W_p + 1, (B,))
            start_d = torch.randint(0, D - D_p + 1, (B,))
        else:
            assert start_h is not None and start_w is not None and start_d is not None

        # convert the start point to a 1d continuous index range list
        indices_h = torch.arange(H_p).view(1, H_p) + start_h.view(B, 1)
        indices_w = torch.arange(W_p).view(1, W_p) + start_w.view(B, 1)
        indices_d = torch.arange(D_p).view(1, D_p) + start_d.view(B, 1)

        # use torch.gather to sequentially sample the indexes from 3 views
        # shape change: (B, C, H, W, D) -> (B, C, P, W, D) -> (B, C, P, P, D) -> (B, C, P, P, P) to the final sampled patch
        sampled_patch = torch.gather(input_tensor, 2, indices_h.unsqueeze(1).unsqueeze(3).unsqueeze(4).expand(-1, C, -1, W, D))
        sampled_patch = torch.gather(sampled_patch, 3, indices_w.unsqueeze(1).unsqueeze(2).unsqueeze(4).expand(-1, C, H_p, -1, D))
        sampled_patch = torch.gather(sampled_patch, 4, indices_d.unsqueeze(1).unsqueeze(2).unsqueeze(3).expand(-1, C, H_p, W_p, -1))

        return sampled_patch, [start_h, start_w, start_d]

    def patch_sampling_return_list(self, input_tensor, patch_size, random=True, start_h=None, start_w=None, start_d=None):
        sampled_patch, start_index_list = self.patch_sampling(input_tensor, patch_size, random, start_h, start_w, start_d)
        return [sampled_patch] * 3, start_index_list

    def sample(self, feats):
        H, W, D = feats.shape[2:]
        patch_tensor, start_index_list = self.patch_sampling(feats, self.patch_size, random=True)
        # generate the sampler dict
        sampler_dict = {"type": "Patch3DSampler", "start_index": start_index_list, "image_shape": [H, W, D], "patch_size": self.patch_size}
        return sampler_dict, patch_tensor   # no duplicate when returning for mlp forward

    def sample_by_dict(self, images, sampler_dict):
        B, C, H, W, D = images.shape
        assert sampler_dict["type"] == "Patch3DSampler"
        assert sampler_dict["image_shape"] == [H, W, D]
        if sampler_dict["patch_size"] != self.patch_size:
            warnings.warn(f"The patch size: {sampler_dict['patch_size']} of the sampler is different from the input patch size: {self.patch_size}, the input patch size will be used.")
            # warnings.warn("The patch size of the sampler is different from the input patch size, the input patch size will be used.")
        start_h, start_w, start_d = sampler_dict["start_index"]
        patch_tensor_list, _ = self.patch_sampling_return_list(images, sampler_dict['patch_size'], random=False, start_h=start_h, start_w=start_w, start_d=start_d)
        # duplicate the patch tensor for 3 times, to be consistent with the SliceSampler, for better code in InpaintModel3D
        return sampler_dict, patch_tensor_list


def create_single_sampler(sub_config):
    if sub_config["type"] == "SliceSampler":
        return SliceSampler(sub_config)
    elif sub_config["type"] == "Patch3DSampler":
        return Patch3DSampler(sub_config)
    else:
        raise NotImplementedError


class CombinedRandomSampler(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.sampler_list = self.create_multi_sampler(config)
        self.sampler_type_ind_dict = self.create_sampler_type_ind_dict(config)
        self.sampler_prob_list = config["Prob_list"]

    @staticmethod
    def create_multi_sampler(config):
        sampler_list = []
        for sub_config in config["Sampler_list"]:
            sampler_list.append(create_single_sampler(sub_config))
        return sampler_list

    @staticmethod
    def create_sampler_type_ind_dict(config):
        sampler_type_ind_dict = {}
        for i, sub_config in enumerate(config["Sampler_list"]):
            sampler_type_ind_dict[sub_config["type"]] = i
        return sampler_type_ind_dict


    def sample(self, aggregated_feats):
        # use numpy to randomly choose a sampler based on corresponding probability
        sampler_index = np.random.choice(len(self.sampler_list), p=self.sampler_prob_list)
        return self.sampler_list[sampler_index].sample(aggregated_feats)

    def sample_by_dict(self, sampler_dict, images):
        # search the sampler index by the type from the sampler dict
        sampler_index = self.sampler_type_ind_dict[sampler_dict["type"]]
        return self.sampler_list[sampler_index].sample_by_dict(images, sampler_dict)



