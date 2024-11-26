import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import torch

from functools import partial

import warnings

from collections import defaultdict

import heapq


def get_rescaled_coords_by_shape(shape_tuple, device, flip=True):
    # this computing process is very heavy and requires a lot of memory on cpu, so it is better to compute it only once and store it in the buffer (for each shape)
    H, W, D, B = shape_tuple
    all_coords = torch.stack(torch.meshgrid([torch.arange(H).to(device), torch.arange(W).to(device), torch.arange(D).to(device)]),
                             dim=-1)  # use cpu to avoid gpu memory overflow
    all_coords = all_coords.view(1, H, W, D, 3).expand(B, H, W, D,
                                                       3)  # [B, H, W, D, 3], generate the coords for each element in the batch

    shape_t = torch.tensor([H, W, D], dtype=torch.float32,
                                                     device=all_coords.device)

    rescaled_coords = -1 + (all_coords + 0.5 ) / shape_t * 2   # [B, H, W, D, 3], 0.5 to lie in the middle of the pixel/voxel
    # the coordinates are rescaled to [-1, 1], the same as the sampled coords, as this is needed in the grid_sample function

    # sample the coords according to the indexes, use the channel dim as the dim to place x, y, z temporarily
    rescaled_coords = torch.einsum("b h w d c->b c h w d", rescaled_coords)  # [B, C(3), H, W, D]

    # NOTE: THIS FLIP IS VERY IMPORTANT
    # if not using this flip, the coords follow the order of [x, y, z], but when grid sampling, the order is [z, y, x] for passing in
    # a very brief example of this feature:
    # import torch
    # a = torch.tensor([[1., 4., 5.], [3., 4., 6.]])
    # print(a.shape)
    # a = a.view((1, 1, 2, 3))
    # c = torch.tensor([[0., -1.], [-1., 0.]])
    # c = c.view((1, 1, 2, 2))
    # d = torch.nn.functional.grid_sample(a, c, align_corners=True)
    # print(d)

    # outs:
    # torch.Size([2, 3])
    # (tensor([[[[1., 4., 5.],
    #            [3., 4., 6.]]]]),
    #  tensor([[[[4., 2.]]]]))

    # thanks for colab to help me find this bug by experimenting with the grid_sample function

    if flip:
        rescaled_coords = torch.flip(rescaled_coords,
                                 dims=[1])  # flip the coords to be consistent with the sampling process

    # final shape: [B, c=3, H, W, D], c=3 means the x, y, z dim

    return rescaled_coords


class SliceSampler(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        # n_layers_each_view: [ 3, 3, 3 ] for each corresponding dim, [H, W, D]
        # self.n_layers_each_view = config["n_layers_each_view"]
        self.n_layers_each_view = config.get("n_layers_each_view", None)    # for training or sampling (while training)
        self.test_batch_size = config.get("test_batch_size", None)  # for testing
        assert self.n_layers_each_view is not None or self.test_batch_size is not None, "n_layers_each_view or test_batch_size should be specified in the config"
        self.shape_freq_buffer_dict = defaultdict(int)
        self.shape_coords_buffer_dict = defaultdict(None)
        self.buffer_max_size = config.get("buffer_max_size", 8)
        self.align_corners = config.get("align_corners", False)

    def sample(self, batch_shape):
        """
        sample and return only the random sample dict
        :param batch_shape:
        :return:
        """
        # randomly sample N slice from each view, combined into a list, [axial_slice_tensor, coronal_slice_tensor, sagittal_slice_tensor]
        # each slice tensor has shape [B, C, n_layers_each_view[i], h, w]
        [random_axial_indexes, random_coronal_indexes, random_sagittal_indexes] = self.gen_random_slice_index(batch_shape)
        # generate the sampler dict
        sampler_dict = {"sampler_obj": self, "type": "SliceSampler", "axial_indexes": random_axial_indexes,
                        "coronal_indexes": random_coronal_indexes, "sagittal_indexes": random_sagittal_indexes, "batch_shape": batch_shape, "image_shape": batch_shape[2:]}
        return sampler_dict

    @staticmethod
    def pack_sampler_dict(sampler_dict):
        sampler_dict.pop("sampler_obj")
        sampler_dict["axial_indexes"] = sampler_dict["axial_indexes"].squeeze(0)
        sampler_dict["coronal_indexes"] = sampler_dict["coronal_indexes"].squeeze(0)
        sampler_dict["sagittal_indexes"] = sampler_dict["sagittal_indexes"].squeeze(0)
        sampler_dict["batch_shape"] = torch.tensor(sampler_dict["batch_shape"])
        sampler_dict["image_shape"] = torch.tensor(sampler_dict["image_shape"])
        return sampler_dict

    def unpack_sampler_dict(self, sampler_dict):
        sampler_dict["sampler_obj"] = self
        sampler_dict["type"] = sampler_dict["type"][0]
        sampler_dict["batch_shape"] = tuple(sampler_dict["batch_shape"][0].tolist())
        sampler_dict["image_shape"] = tuple(sampler_dict["image_shape"][0].tolist())
        return sampler_dict


    def sample_image(self, image_shape):
        # sent in image shape: (C, H, W, D)
        batch_shape = (1, *image_shape)
        return self.sample(batch_shape)


    def gen_random_slice_index(self, batch_shape):
        B, C, H, W, D = batch_shape
        random_axial_indexes = torch.randint(0, H, (B, self.n_layers_each_view[0]))
        random_coronal_indexes = torch.randint(0, W, (B, self.n_layers_each_view[1]))
        random_sagittal_indexes = torch.randint(0, D, (B, self.n_layers_each_view[2]))
        return [random_axial_indexes, random_coronal_indexes, random_sagittal_indexes]

    def sample_embedding(self, coords, sampler_dict, embed_fns, device):
        # coords: [B, c=3, H, W, D]
        # embed_fns: a list of embedding functions
        # return the sampled embedding
        B, c, H, W, D = coords.shape
        axial_indexes, coronal_indexes, sagittal_indexes = sampler_dict["axial_indexes"], sampler_dict["coronal_indexes"], sampler_dict["sagittal_indexes"]
        # sample first
        axial_s_coords = torch.gather(coords, 2,
                                           axial_indexes.view(B, 1, self.n_layers_each_view[0], 1, 1).expand(B, c, self.n_layers_each_view[0], W, D)) # shape: [B, c=3, n_layers_each_view[0], W, D]
        coronal_s_coords = torch.gather(coords, 3,
                                            coronal_indexes.view(B, 1, 1, self.n_layers_each_view[1], 1).expand(B, c, H, self.n_layers_each_view[1], D)) # shape: [B, c=3, H, n_layers_each_view[1], D]
        sagittal_s_coords = torch.gather(coords, 4,
                                            sagittal_indexes.view(B, 1, 1, 1, self.n_layers_each_view[2]).expand(B, c, H, W, self.n_layers_each_view[2])) # shape: [B, c=3, H, W, n_layers_each_view[2]]
        # batch embedding the sampled coordinates secondly on the given device
        embed = partial(self.embed, embed_fns=embed_fns, device=device)
        [axial_s_e_coords, coronal_s_e_coords, sagittal_s_e_coords] = map(embed, [axial_s_coords, coronal_s_coords, sagittal_s_coords])
        # s for sampled, e for embedded
        return [axial_s_e_coords, coronal_s_e_coords, sagittal_s_e_coords]

    @staticmethod
    def embed(s_coords, embed_fns, device):
        s_coords = s_coords.to(device)
        embed_res = []
        for embed_fn in embed_fns:
            s_e_coords = embed_fn(s_coords)
            embed_res.append(s_e_coords)
        # stack in the channel dim
        embed_stack = torch.stack(embed_res, dim=1)  # shape: [B, num_fns, c=3, n_layers_each_view[i], h, w]
        B, num_fns, c, n_layers_each_view_i, h, w = embed_stack.shape
        embed_stack = embed_stack.view(B, num_fns * c, n_layers_each_view_i, h, w)
        return embed_stack



    def interpolate_sampled_feats(self, feats, size, sampler_dict, nearest=False, bias=None, padding_mode="zeros", clamp=False):
        """
        interpolate the sampled feats to the same shape as the before down-sampled feats (image-level actually)
        :param nearest: whether to use nearest sampling for feature interpolation
        :param feats:
        :param size: the image_shape parameter acquired from the sampler_dict/batch
        :param sampler_dict: for the SliceSampler, "axial_indexes": random_axial_indexes (shape: [B, n_layers_each_view[0]]), so on
        :param bias: the bias to be added on the rescaled coords
        :param padding_mode: the padding mode for grid_sample
        :param clamp: whether to clamp the rescaled coords to [-1, 1]
        :return:
        """

        # first generate the re-scaled coordinates of the slices
        # then sample the feats according to the re-scaled coordinates, get the interpolation results of the feats for the sampled slices
        B, C, h, w, d = feats.shape
        device = feats.device
        H, W, D = size    # image shape
        assert H % h == 0 and W % w == 0 and D % d == 0, f"image shape {size} should be divisible by the feats shape {feats.shape}"
        axial_indexes, coronal_indexes, sagittal_indexes = sampler_dict["axial_indexes"], sampler_dict["coronal_indexes"], sampler_dict["sagittal_indexes"]

        if self.shape_freq_buffer_dict[(H, W, D, B, device)] == 0:
            rescaled_coords = get_rescaled_coords_by_shape((H, W, D, B), device)
            self.shape_freq_buffer_dict[(H, W, D, B, device)] += 1
            # when the freq is high but the coords is not stored yet, update the coords:
            if (H, W, D, B, device) in heapq.nlargest(self.buffer_max_size, self.shape_freq_buffer_dict,
                                                      key=self.shape_freq_buffer_dict.get):
                self.shape_coords_buffer_dict[(H, W, D, B, device)] = rescaled_coords
                # delete the previous coords in the buffer with the smallest freq if the buffer is full
                if len(self.shape_freq_buffer_dict) > self.buffer_max_size:
                    min_freq_shape = heapq.nsmallest(1, self.shape_freq_buffer_dict, key=self.shape_freq_buffer_dict.get)[0]
                    if min_freq_shape != (H, W, D, B, device):
                        del self.shape_coords_buffer_dict[min_freq_shape]
        else:
            rescaled_coords = self.shape_coords_buffer_dict[(H, W, D, B, device)]
            self.shape_freq_buffer_dict[(H, W, D, B, device)] += 1

        if bias is not None:
            if isinstance(bias, list):
                bias = torch.tensor(bias, device=rescaled_coords.device)
            elif isinstance(bias, torch.Tensor):
                bias = bias.to(rescaled_coords.device)
            else:
                raise ValueError("bias should be a list or a tensor")
            eps_shift = 1e-6
            rescaled_coords = rescaled_coords + bias.view(1, 3, 1, 1, 1) + eps_shift
            if clamp:
                rescaled_coords = torch.clamp(rescaled_coords, -1 + 1e-6, 1 - 1e-6)

        _, [axial_rescaled_coords, coronal_rescaled_coords, sagittal_rescaled_coords] = (
            self.sample_on_feats(rescaled_coords, axial_indexes, coronal_indexes, sagittal_indexes, random=False, reshape=True))

        # interpolate the feats using F.grid_sample on gpu

        if not nearest:
            axial_feats = F.grid_sample(feats, axial_rescaled_coords.to(feats.device), align_corners=self.align_corners, padding_mode=padding_mode)
            coronal_feats = F.grid_sample(feats, coronal_rescaled_coords.to(feats.device), align_corners=self.align_corners, padding_mode=padding_mode)
            sagittal_feats = F.grid_sample(feats, sagittal_rescaled_coords.to(feats.device), align_corners=self.align_corners, padding_mode=padding_mode)
        else:
            axial_feats = F.grid_sample(feats, axial_rescaled_coords.to(feats.device), align_corners=self.align_corners, mode="nearest", padding_mode=padding_mode)
            coronal_feats = F.grid_sample(feats, coronal_rescaled_coords.to(feats.device), align_corners=self.align_corners, mode="nearest", padding_mode=padding_mode)
            sagittal_feats = F.grid_sample(feats, sagittal_rescaled_coords.to(feats.device), align_corners=self.align_corners, mode="nearest", padding_mode=padding_mode)

        return [axial_feats, coronal_feats, sagittal_feats]

    def sample_on_feats(self, feats, axial_indexes, coronal_indexes, sagittal_indexes, random=False, reshape=False):
        # feats: [B, C, H, W, D]
        # randomly sample N slice from each view, combined into a list, [axial_slice_tensor, coronal_slice_tensor, sagittal_slice_tensor]
        # each slice tensor has shape [B, C, n_layers_each_view[i], h, w]
        B, C, H, W, D = feats.shape
        if random:
            [random_axial_indexes, random_coronal_indexes, random_sagittal_indexes] = self.gen_random_slice_index(feats.shape)
        else:
            random_axial_indexes, random_coronal_indexes, random_sagittal_indexes = axial_indexes, coronal_indexes, sagittal_indexes
        # use torch.gather to collect the corresponding slices
        axial_slice_tensor = torch.gather(feats, 2,
                                       random_axial_indexes.view(B, 1, self.n_layers_each_view[0], 1, 1).expand(B, C, self.n_layers_each_view[0], W, D).to(feats.device))
        coronal_slice_tensor = torch.gather(feats, 3,
                                        random_coronal_indexes.view(B, 1, 1, self.n_layers_each_view[1], 1).expand(B, C, H, self.n_layers_each_view[1], D).to(feats.device))
        sagittal_slice_tensor = torch.gather(feats, 4,
                                            random_sagittal_indexes.view(B, 1, 1, 1, self.n_layers_each_view[2]).expand(B, C, H, W, self.n_layers_each_view[2]).to(feats.device))
        # when reshaped, put the channel dim in the last
        if reshape:
            axial_slice_tensor = axial_slice_tensor.permute((0, 2, 3, 4, 1)).contiguous()
            coronal_slice_tensor = coronal_slice_tensor.permute((0, 2, 3, 4, 1)).contiguous()
            sagittal_slice_tensor = sagittal_slice_tensor.permute((0, 2, 3, 4, 1)).contiguous()

        # generate the sampler dict
        sampler_dict = {"sampler_obj": self, "type": "SliceSampler", "axial_indexes": random_axial_indexes,
                        "coronal_indexes": random_coronal_indexes, "sagittal_indexes": random_sagittal_indexes, "batch_shape": feats.shape, "image_shape": feats.shape[2:]}
        return sampler_dict, [axial_slice_tensor, coronal_slice_tensor, sagittal_slice_tensor]

    @staticmethod
    def sample_by_dict(images, sampler_dict):
        # images: [B, C, H, W, D]
        # sampler_dict: {"type": "SliceSampler", "axial_indexes": random_axial_indexes,
        #                     "coronal_indexes": random_coronal_indexes, "sagittal_indexes": random_sagittal_indexes}
        B, C, H, W, D = images.shape
        assert sampler_dict["type"] == "SliceSampler"
        assert sampler_dict["image_shape"] == (H, W, D), f"image shape {images.shape[2:]} should be consistent with the sampler_dict image shape {sampler_dict['image_shape']}"
        random_axial_indexes, H_n = sampler_dict["axial_indexes"], sampler_dict["axial_indexes"].shape[1] # the axial indexes has shape: (B, n_layers_each_view[0])
        random_coronal_indexes, W_n = sampler_dict["coronal_indexes"], sampler_dict["coronal_indexes"].shape[1]
        random_sagittal_indexes, D_n = sampler_dict["sagittal_indexes"], sampler_dict["sagittal_indexes"].shape[1]
        axial_slice_tensor = torch.gather(images, 2,
                                          random_axial_indexes.view(B, 1, H_n, 1, 1).expand(B, C, H_n, W, D).to(images.device))
        coronal_slice_tensor = torch.gather(images, 3,
                                            random_coronal_indexes.view(B, 1, 1, W_n, 1).expand(B, C, H, W_n, D).to(images.device))
        sagittal_slice_tensor = torch.gather(images, 4,
                                                random_sagittal_indexes.view(B, 1, 1, 1, D_n).expand(B, C, H, W, D_n).to(images.device))
        return [axial_slice_tensor, coronal_slice_tensor, sagittal_slice_tensor]

    def sample_image_by_dict(self, images, sampler_dict):
        # images: [C, H, W, D]
        images = images.unsqueeze(0)
        sampled_image_list = self.sample_by_dict(images, sampler_dict)
        # squeeze into image level
        for i in range(3):
            sampled_image_list[i] = sampled_image_list[i].squeeze(0)
        return sampled_image_list


    def create_sampler_dict_list(self, batch_shape):
        # batch_shape: [B, C, H, W, D]
        # return a list of sampler_dict
        # default to split on the H dim, but actually each dim is ok and the same for mlp decoder
        # note: currently use a very ugly way to avoid modifying previous functions, sample [bs, 1, 1] slices for axial, coronal sagittal views
        # note: sample for coronal and sagittal views is only to avoid bugs in the previous functions, the sampled results are not used
        # todo: modify the previous functions to support sampling for only axial view in the future
        assert self.test_batch_size is not None, "test_batch_size should be specified in the config"
        self.n_layers_each_view = [self.test_batch_size, 1, 1]
        B, C, H, W, D = batch_shape
        # currently split on H dim is only supported, but actually each dim is ok and the same for mlp decoder
        n_iters = int(np.ceil(H / self.test_batch_size))
        sampler_dict_list = []
        for i in range(n_iters):
            start_index = i * self.test_batch_size
            end_index = min((i + 1) * self.test_batch_size, H)
            # generate the sampler dict
            axial_indexes = torch.arange(start_index, end_index).unsqueeze(0).expand(B, -1)
            coronal_indexes = torch.tensor([0,]).unsqueeze(0).expand(B, -1)
            sagittal_indexes = torch.tensor([0,]).unsqueeze(0).expand(B, -1)
            sampler_dict = {"sampler_obj": self, "type": "SliceSampler", "axial_indexes": axial_indexes,
                            "coronal_indexes": coronal_indexes, "sagittal_indexes": sagittal_indexes, "batch_shape": batch_shape, "image_shape": batch_shape[2:]}
            sampler_dict_list.append(sampler_dict)

        return sampler_dict_list


class Patch3DSampler(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.patch_size = config["patch_size"]
        # self.patch_num = config["patch_num"]
        # todo: currently only one patch can be generated for one image within a batch, this should be modified to support multiple patches
        # todo: this is ok now, because a bigger patch / more small patches, which one is better is not for sure, currently I turn the patch size bigger instead
        # todo: this can be interesting in further research

        self.shape_freq_buffer_dict = defaultdict(int)
        self.shape_coords_buffer_dict = defaultdict(None)
        self.buffer_max_size = config.get("buffer_max_size", 8)

        self.align_corners = config.get("align_corners", False)

    def sample(self, batch_shape):
        """
        sample and return only the random sample dict
        :param batch_shape:
        :return:
        """
        [start_h, start_w, start_d] = self.gen_random_start_index(batch_shape, self.patch_size)
        # generate the sampler dict
        sampler_dict = {"sampler_obj": self, "type": "Patch3DSampler", "start_index": [start_h, start_w, start_d],  "patch_size": self.patch_size, "batch_shape": batch_shape, "image_shape": batch_shape[2:]}
        return sampler_dict
    
    @staticmethod
    def pack_sampler_dict(sampler_dict):
        sampler_dict.pop("sampler_obj")
        sampler_dict["start_index"] = torch.tensor(sampler_dict["start_index"])
        sampler_dict["patch_size"] = torch.tensor(sampler_dict["patch_size"])
        sampler_dict["batch_shape"] = torch.tensor(sampler_dict["batch_shape"])
        sampler_dict["image_shape"] = torch.tensor(sampler_dict["image_shape"])
        return sampler_dict

    def unpack_sampler_dict(self, sampler_dict):
        sampler_dict["sampler_obj"] = self
        sampler_dict["type"] = sampler_dict["type"][0]
        # ugly implementation due to the sampler_dict format is [(B,), (B,), (B,)], and the original start_index after data loading is (B, 3)
        # so need to permute the start_index to (3, B) and split it into 3 tensors
        sampler_dict["start_index"] = [index.squeeze(0) for index in sampler_dict["start_index"].permute((1, 0)).split(1, dim=0)]
        # sampler_dict["start_index"] = sampler_dict["start_index"][0]
        sampler_dict["patch_size"] = sampler_dict["patch_size"][0].tolist()
        sampler_dict["batch_shape"] = tuple(sampler_dict["batch_shape"][0].tolist())
        sampler_dict["image_shape"] = tuple(sampler_dict["image_shape"][0].tolist())
        return sampler_dict
        
    

    def sample_image(self, image_shape):
        # sent in image shape: (C, H, W, D)
        batch_shape = (1, *image_shape)
        return self.sample(batch_shape)

    @staticmethod
    def gen_random_start_index(batch_shape, patch_size):
        B, C, H, W, D = batch_shape
        H_p, W_p, D_p = patch_size
        assert H >= H_p and W >= W_p and D >= D_p, "H: {}, W: {}, D: {} should be larger than the patch size: {}".format(H, W, D, patch_size)
        start_h = torch.randint(0, H - H_p + 1, (B, ))
        start_w = torch.randint(0, W - W_p + 1, (B, ))
        start_d = torch.randint(0, D - D_p + 1, (B, ))
        return [start_h, start_w, start_d]


    def sample_embedding(self, coords, sampler_dict, embed_fns, device):
        # coords: [B, c=3, H, W, D]
        # embed_fns: a list of embedding functions
        # return the sampled embedding
        B, c, H, W, D = coords.shape
        start_h, start_w, start_d = sampler_dict["start_index"]
        # sample patches first based on start_h/w/d
        sampled_patch, _ = self.sampling_on_feats(coords, self.patch_size, random=False, start_h=start_h, start_w=start_w, start_d=start_d, reshape=True)
        # (B, P, P, P, c=3) shape for sampled_patch
        # embedding the sampled coordinates secondly on the given device
        sampled_patch = sampled_patch.to(device)
        embed_res = []
        for embed_fn in embed_fns:
            s_e_patch = embed_fn(sampled_patch)
            embed_res.append(s_e_patch)
        # stack in the channel dim
        embed_stack = torch.stack(embed_res, dim=1)  # shape: [B, num_fns, P, P, P, c(=3)]
        B, num_fns, P_h, P_w, P_d, c = embed_stack.shape
        embed_stack = embed_stack.permute((0, 1, 5, 2, 3, 4)).reshape(B, -1, P_h, P_w, P_d)
        return [embed_stack, embed_stack.clone(), embed_stack.clone()]  # duplicate the patch tensor for 3 times, to be consistent with the SliceSampler, for better code in InpaintModel3D


    # todo: this should be modified, add the patch_num as the number of patches to sample within each element in a batch
    # sampling patch according to random start h, w, d of each dim
    def sampling_on_feats(self, input_tensor, patch_size, random=True, start_h=None, start_w=None, start_d=None, reshape=False):
        # input_tensor: (B, C, H, W, D), patch_size (P, P, P)
        B, C, H, W, D = input_tensor.shape
        # assert patch_size[0] == patch_size[1] == patch_size[2]
        assert H >= patch_size[0] and W >= patch_size[1] and D >= patch_size[2], "H: {}, W: {}, D: {} should be larger than the patch size: {}".format(H, W, D, patch_size)
        H_p, W_p, D_p = patch_size

        if random:
            # randomly generate the start point of sampling
            [start_h, start_w, start_d] = self.gen_random_start_index(input_tensor.shape, patch_size)
        else:
            assert start_h is not None and start_w is not None and start_d is not None

        # convert the start point to a 1d continuous index range list
        indices_h = torch.arange(H_p).view(1, H_p).to(input_tensor.device) + start_h.view(B, 1).to(input_tensor.device)
        indices_w = torch.arange(W_p).view(1, W_p).to(input_tensor.device) + start_w.view(B, 1).to(input_tensor.device)
        indices_d = torch.arange(D_p).view(1, D_p).to(input_tensor.device) + start_d.view(B, 1).to(input_tensor.device)

        # use torch.gather to sequentially sample the indexes from 3 views
        # shape change: (B, C, H, W, D) -> (B, C, P, W, D) -> (B, C, P, P, D) -> (B, C, P, P, P) to the final sampled patch
        sampled_patch = torch.gather(input_tensor, 2, indices_h.unsqueeze(1).unsqueeze(3).unsqueeze(4).expand(-1, C, -1, W, D))
        sampled_patch = torch.gather(sampled_patch, 3, indices_w.unsqueeze(1).unsqueeze(2).unsqueeze(4).expand(-1, C, H_p, -1, D))
        sampled_patch = torch.gather(sampled_patch, 4, indices_d.unsqueeze(1).unsqueeze(2).unsqueeze(3).expand(-1, C, H_p, W_p, -1))

        if reshape:
            sampled_patch = sampled_patch.permute((0, 2, 3, 4, 1)).contiguous()

        return sampled_patch, [start_h, start_w, start_d]

    def interpolate_sampled_feats(self, feats, size, sampler_dict, return_list=True, nearest=False, bias=None, padding_mode="zeros", clamp=False):
        """
        interpolate the sampled feats to the same shape as the before down-sampled feats (image-level actually)
        :param feats:
        :param size: the image_shape parameter acquired from the sampler_dict/batch
        :param sampler_dict: for the Patch3DSampler, "start_index": [start_h, start_w, start_d],  "patch_size": self.patch_size
        :param return_list: whether to return a list of the same element, for better code in InpaintModel3D
        :param nearest: whether to use nearest sampling for feature interpolation
        :param bias: the bias to be added on the rescaled coords
        :param padding_mode: the padding mode for grid_sample
        :param clamp: whether to clamp the rescaled coords to [-1, 1]
        :return:

        """
        # first generate the re-scaled coordinates of the patches
        # then sample the feats according to the re-scaled coordinates, get the interpolation results of the feats for the sampled slices
        B, C, h, w, d = feats.shape
        device = feats.device
        H, W, D = size  # image shape
        assert H % h == 0 and W % w == 0 and D % d == 0, f"image shape {size} should be divisible by the feats shape {feats.shape}"

        start_index = sampler_dict["start_index"]
        patch_size = sampler_dict["patch_size"]

        if self.shape_freq_buffer_dict[(H, W, D, B, device)] == 0:
            rescaled_coords = get_rescaled_coords_by_shape((H, W, D, B), device)
            self.shape_freq_buffer_dict[(H, W, D, B, device)] += 1
            # when the freq is high but the coords is not stored yet, update the coords:
            if (H, W, D, B, device) in heapq.nlargest(self.buffer_max_size, self.shape_freq_buffer_dict,
                                              key=self.shape_freq_buffer_dict.get):
                self.shape_coords_buffer_dict[(H, W, D, B, device)] = rescaled_coords
                # delete the previous coords in the buffer with the smallest freq if the buffer is full
                if len(self.shape_freq_buffer_dict) > self.buffer_max_size:
                    min_freq_shape = heapq.nsmallest(1, self.shape_freq_buffer_dict, key=self.shape_freq_buffer_dict.get)[0]
                    if min_freq_shape != (H, W, D, B, device):
                        del self.shape_coords_buffer_dict[min_freq_shape]
        else:
            rescaled_coords = self.shape_coords_buffer_dict[(H, W, D, B, device)]
            self.shape_freq_buffer_dict[(H, W, D, B, device)] += 1

        if bias is not None:
            if isinstance(bias, list):
                bias = torch.tensor(bias, device=rescaled_coords.device)
            elif isinstance(bias, torch.Tensor):
                bias = bias.to(rescaled_coords.device)
            else:
                raise ValueError("bias should be a list or a tensor")
            eps_shift = 1e-6
            rescaled_coords = rescaled_coords + bias.view(1, 3, 1, 1, 1) + eps_shift
            if clamp:
                rescaled_coords = torch.clamp(rescaled_coords, -1 + 1e-6, 1 - 1e-6)

        # sample patches first based on start_h/w/d
        sampled_patch_coords, _ = self.sampling_on_feats(rescaled_coords, patch_size, random=False, start_h=start_index[0], start_w=start_index[1], start_d=start_index[2], reshape=True)

        # interpolate the feats using F.grid_sample on gpu
        sampled_patch_coords = sampled_patch_coords.to(feats.device)
        if not nearest:
            sampled_patch_feats = F.grid_sample(feats, sampled_patch_coords, align_corners=self.align_corners, padding_mode=padding_mode)
        else:
            sampled_patch_feats = F.grid_sample(feats, sampled_patch_coords, align_corners=self.align_corners, mode="nearest", padding_mode=padding_mode)

        if return_list:
            return [sampled_patch_feats, sampled_patch_feats.clone(), sampled_patch_feats.clone()]
        else:
            return sampled_patch_feats

    def sampling_on_feats_return_list(self, input_tensor, patch_size, random=True, start_h=None, start_w=None, start_d=None):
        sampled_patch, start_index_list = self.sampling_on_feats(input_tensor, patch_size, random, start_h, start_w, start_d)
        return [sampled_patch, sampled_patch.clone(), sampled_patch.clone()], start_index_list


    def sample_by_dict(self, images, sampler_dict):
        B, C, H, W, D = images.shape
        assert sampler_dict["type"] == "Patch3DSampler"
        assert sampler_dict["image_shape"] == (H, W, D), f"image shape {images.shape[2:]} should be consistent with the sampler_dict image shape {sampler_dict['image_shape']}"
        if sampler_dict["patch_size"] != self.patch_size:
            warnings.warn(f"The patch size: {sampler_dict['patch_size']} of the sampler is different from the input patch size: {self.patch_size}, the input patch size will be used.")
            # warnings.warn("The patch size of the sampler is different from the input patch size, the input patch size will be used.")
        start_h, start_w, start_d = sampler_dict["start_index"]
        patch_tensor_list, _ = self.sampling_on_feats_return_list(images, sampler_dict['patch_size'], random=False, start_h=start_h, start_w=start_w, start_d=start_d)
        # duplicate the patch tensor for 3 times, to be consistent with the SliceSampler, for better code in InpaintModel3D
        return patch_tensor_list

    def sample_image_by_dict(self, images, sampler_dict):
        # images: [C, H, W, D]
        images = images.unsqueeze(0)
        sampled_image_list = self.sample_by_dict(images, sampler_dict)
        # squeeze into image level
        for i in range(3):
            sampled_image_list[i] = sampled_image_list[i].squeeze(0)
        return sampled_image_list


class LowRes3DSampler(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.down_scale_factor = config["down_scale_factor"]
        self.shape_freq_buffer_dict = defaultdict(int)
        self.shape_coords_buffer_dict = defaultdict(None)
        self.buffer_max_size = config.get("buffer_max_size", 8)
        self.align_corners = config.get("align_corners", False)

    def sample(self, batch_shape):
        """
        sample and return only the random sample dict
        :param batch_shape:
        :return:
        """
        [start_h, start_w, start_d] = self.gen_random_start_index(batch_shape, self.down_scale_factor)
        # generate the sampler dict
        sampler_dict = {"sampler_obj": self, "type": "LowRes3DSampler", "start_index": [start_h, start_w, start_d],
                        "down_scale_factor": self.down_scale_factor, "batch_shape": batch_shape, "image_shape": batch_shape[2:]}
        # the start_h, start_w, and start_d means the starting index of the low-res image from the high-res image
        return sampler_dict

    @staticmethod
    def gen_random_start_index(batch_shape, down_scale_factor):
        B, C, H, W, D = batch_shape
        assert isinstance(down_scale_factor, int) and down_scale_factor > 1
        start_h = torch.randint(0, down_scale_factor, (B,))
        start_w = torch.randint(0, down_scale_factor, (B,))
        start_d = torch.randint(0, down_scale_factor, (B,))
        return [start_h, start_w, start_d]

    @staticmethod
    def pack_sampler_dict(sampler_dict):
        sampler_dict.pop("sampler_obj")
        sampler_dict["start_index"] = torch.tensor(sampler_dict["start_index"])
        sampler_dict["down_scale_factor"] = torch.tensor(sampler_dict["down_scale_factor"])
        sampler_dict["batch_shape"] = torch.tensor(sampler_dict["batch_shape"])
        sampler_dict["image_shape"] = torch.tensor(sampler_dict["image_shape"])
        return sampler_dict

    def unpack_sampler_dict(self, sampler_dict):
        sampler_dict["sampler_obj"] = self
        sampler_dict["type"] = sampler_dict["type"][0]
        # ugly implementation due to the sampler_dict format is [(B,), (B,), (B,)], and the original start_index after data loading is (B, 3)
        # so need to permute the start_index to (3, B) and split it into 3 tensors
        sampler_dict["start_index"] = [index.squeeze(0) for index in
                                       sampler_dict["start_index"].permute((1, 0)).split(1, dim=0)]
        # sampler_dict["start_index"] = sampler_dict["start_index"][0]
        sampler_dict["down_scale_factor"] = sampler_dict["down_scale_factor"][0].tolist()
        sampler_dict["batch_shape"] = tuple(sampler_dict["batch_shape"][0].tolist())
        sampler_dict["image_shape"] = tuple(sampler_dict["image_shape"][0].tolist())
        return sampler_dict

    def sample_image(self, image_shape):
        # sent in image shape: (C, H, W, D)
        batch_shape = (1, *image_shape)
        return self.sample(batch_shape)

    def sample_embedding(self, coords, sampler_dict, embed_fns, device):
        # coords: [B, c=3, H, W, D]
        # embed_fns: a list of embedding functions
        # return the sampled embedding
        B, c, H, W, D = coords.shape
        start_h, start_w, start_d = sampler_dict["start_index"]
        # sample patches first based on start_h/w/d
        sampled_low_res, _ = self.sampling_on_feats(coords, self.down_scale_factor, random=False, start_h=start_h, start_w=start_w, start_d=start_d, reshape=True)
        # (B, H_d, W_d, D_d, c=3) shape for sample_low_res_3d_image
        # embedding the sampled coordinates secondly on the given device
        sampled_low_res = sampled_low_res.to(device)
        embed_res = []
        for embed_fn in embed_fns:
            s_e_low_res = embed_fn(sampled_low_res)
            embed_res.append(s_e_low_res)
        # stack in the channel dim
        embed_stack = torch.stack(embed_res, dim=1)
        B, num_fns, H_d, W_d, D_d, c = embed_stack.shape
        embed_stack = embed_stack.permute((0, 1, 5, 2, 3, 4)).reshape(B, -1, H_d, W_d, D_d)
        return [embed_stack, embed_stack.clone(), embed_stack.clone()]


    def sampling_on_feats(self, input_tensor, down_scale_factor, random=True, start_h=None, start_w=None, start_d=None, reshape=False):
        B, C, H, W, D = input_tensor.shape

        if random:
            # randomly generate the start point of sampling
            [start_h, start_w, start_d] = self.gen_random_start_index(input_tensor.shape, down_scale_factor)
        else:
            assert start_h is not None and start_w is not None and start_d is not None

        H_d, W_d, D_d = H // down_scale_factor, W // down_scale_factor, D // down_scale_factor

        # convert the start point to a 1d continuous index range list
        indices_h = torch.arange(H_d).view(1, H_d).to(input_tensor.device) * down_scale_factor + start_h.view(B, 1).to(input_tensor.device)
        indices_w = torch.arange(W_d).view(1, W_d).to(input_tensor.device) * down_scale_factor + start_w.view(B, 1).to(input_tensor.device)
        indices_d = torch.arange(D_d).view(1, D_d).to(input_tensor.device) * down_scale_factor + start_d.view(B, 1).to(input_tensor.device)

        # use torch.gather to sequentially sample the indexes from 3 views
        # shape change: (B, C, H, W, D) -> (B, C, P, W, D) -> (B, C, P, P, D) -> (B, C, P, P, P) to the final sampled patch
        sampled_low_res = torch.gather(input_tensor, 2, indices_h.unsqueeze(1).unsqueeze(3).unsqueeze(4).expand(-1, C, -1, W, D))
        sampled_low_res = torch.gather(sampled_low_res, 3, indices_w.unsqueeze(1).unsqueeze(2).unsqueeze(4).expand(-1, C, H_d, -1, D))
        sampled_low_res = torch.gather(sampled_low_res, 4, indices_d.unsqueeze(1).unsqueeze(2).unsqueeze(3).expand(-1, C, H_d, W_d, -1))

        if reshape:
            sampled_low_res = sampled_low_res.permute((0, 2, 3, 4, 1)).contiguous()

        return sampled_low_res, [start_h, start_w, start_d]


    def interpolate_sampled_feats(self, feats, size, sampler_dict, return_list=True, nearest=False, bias=None, padding_mode="zeros", clamp=False):
        """
        interpolate the sampled feats to the same shape as the before down-sampled feats (image-level actually)
        :param feats:
        :param size: the image_shape parameter acquired from the sampler_dict/batch
        :param sampler_dict: for the Patch3DSampler, "start_index": [start_h, start_w, start_d],  "patch_size": self.patch_size
        :param return_list: whether to return a list of the same element, for better code in InpaintModel3D
        :param nearest: whether to use nearest sampling for feature interpolation
        :param bias: the bias to be added on the rescaled coords
        :param padding_mode: the padding mode for grid_sample
        :param clamp: whether to clamp the rescaled coords to [-1, 1]
        :return:

        """
        # first generate the re-scaled coordinates of the patches
        # then sample the feats according to the re-scaled coordinates, get the interpolation results of the feats for the sampled slices
        B, C, h, w, d = feats.shape
        device = feats.device
        H, W, D = size  # image shape
        assert H % h == 0 and W % w == 0 and D % d == 0, f"image shape {size} should be divisible by the feats shape {feats.shape}"

        start_index = sampler_dict["start_index"]
        down_scale_factor = sampler_dict["down_scale_factor"]

        if self.shape_freq_buffer_dict[(H, W, D, B, device)] == 0:
            rescaled_coords = get_rescaled_coords_by_shape((H, W, D, B), device)
            self.shape_freq_buffer_dict[(H, W, D, B, device)] += 1
            # when the freq is high but the coords is not stored yet, update the coords:
            if (H, W, D, B, device) in heapq.nlargest(self.buffer_max_size, self.shape_freq_buffer_dict,
                                              key=self.shape_freq_buffer_dict.get):
                self.shape_coords_buffer_dict[(H, W, D, B, device)] = rescaled_coords
                # delete the previous coords in the buffer with the smallest freq if the buffer is full
                if len(self.shape_freq_buffer_dict) > self.buffer_max_size:
                    min_freq_shape = heapq.nsmallest(1, self.shape_freq_buffer_dict, key=self.shape_freq_buffer_dict.get)[0]
                    if min_freq_shape != (H, W, D, B, device):
                        del self.shape_coords_buffer_dict[min_freq_shape]
        else:
            rescaled_coords = self.shape_coords_buffer_dict[(H, W, D, B, device)]
            self.shape_freq_buffer_dict[(H, W, D, B, device)] += 1

        if bias is not None:
            if isinstance(bias, list):
                bias = torch.tensor(bias, device=rescaled_coords.device)
            elif isinstance(bias, torch.Tensor):
                bias = bias.to(rescaled_coords.device)
            else:
                raise ValueError("bias should be a list or a tensor")
            eps_shift = 1e-6
            rescaled_coords = rescaled_coords + bias.view(1, 3, 1, 1, 1) + eps_shift
            if clamp:
                rescaled_coords = torch.clamp(rescaled_coords, -1 + 1e-6, 1 - 1e-6)

        # sample low res image first based on start_h/w/d
        sampled_low_res_coords, _ = self.sampling_on_feats(rescaled_coords, down_scale_factor, random=False,
                                                         start_h=start_index[0], start_w=start_index[1],
                                                         start_d=start_index[2], reshape=True)

        # interpolate the feats using F.grid_sample on gpu
        sampled_low_res_coords = sampled_low_res_coords.to(feats.device)
        if not nearest:
            sampled_low_res_feats = F.grid_sample(feats, sampled_low_res_coords, align_corners=self.align_corners,
                                                padding_mode=padding_mode)
        else:
            sampled_low_res_feats = F.grid_sample(feats, sampled_low_res_coords, align_corners=self.align_corners,
                                                mode="nearest", padding_mode=padding_mode)

        if return_list:
            return [sampled_low_res_feats, sampled_low_res_feats.clone(), sampled_low_res_feats.clone()]
        else:
            return sampled_low_res_feats


    def sampling_on_feats_return_list(self, input_tensor, down_scale_factor, random=True, start_h=None, start_w=None, start_d=None):
        sampled_low_res, start_index_list = self.sampling_on_feats(input_tensor, down_scale_factor, random, start_h, start_w, start_d)
        return [sampled_low_res, sampled_low_res.clone(), sampled_low_res.clone()], start_index_list


    def sample_by_dict(self, images, sampler_dict):
        B, C, H, W, D = images.shape
        assert sampler_dict["type"] == "LowRes3DSampler"
        assert sampler_dict["image_shape"] == (H, W, D), f"image shape {images.shape[2:]} should be consistent with the sampler_dict image shape {sampler_dict['image_shape']}"
        if sampler_dict["down_scale_factor"] != self.down_scale_factor:
            warnings.warn(f"The down_scale_factor: {sampler_dict['down_scale_factor']} of the sampler is different from the input down_scale_factor: {self.down_scale_factor}, the input down_scale_factor will be used.")
        start_h, start_w, start_d = sampler_dict["start_index"]
        low_res_tensor_list, _ = self.sampling_on_feats_return_list(images, sampler_dict['down_scale_factor'], random=False, start_h=start_h, start_w=start_w, start_d=start_d)
        return low_res_tensor_list

    def sample_image_by_dict(self, images, sampler_dict):
        # images: [C, H, W, D]
        images = images.unsqueeze(0)
        sampled_image_list = self.sample_by_dict(images, sampler_dict)
        # squeeze into image level
        for i in range(3):
            sampled_image_list[i] = sampled_image_list[i].squeeze(0)
        return sampled_image_list



def create_single_sampler(sub_config):
    if sub_config["type"] == "SliceSampler":
        return SliceSampler(sub_config)
    elif sub_config["type"] == "Patch3DSampler":
        return Patch3DSampler(sub_config)
    elif sub_config["type"] == "LowRes3DSampler":
        return LowRes3DSampler(sub_config)
    else:
        raise NotImplementedError

# a general sampling way to sample from the input images/features
def sample_by_dict(images, sampler_dict):
    sampler = sampler_dict["sampler_obj"]
    return sampler.sample_by_dict(images, sampler_dict)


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


    def sample(self, batch_shape):
        # use numpy to randomly choose a sampler based on corresponding probability
        # and then just generate the sampler dict
        sampler_index = np.random.choice(len(self.sampler_list), p=self.sampler_prob_list)
        return self.sampler_list[sampler_index].sample(batch_shape)

    def sample_image(self, image_shape):
        # sent in image shape: (C, H, W, D)
        sampler_index = np.random.choice(len(self.sampler_list), p=self.sampler_prob_list)
        return self.sampler_list[sampler_index].sample_image(image_shape)


    def sample_by_dict(self, images, sampler_dict):
        # search the sampler index by the type from the sampler dict
        sampler_index = self.sampler_type_ind_dict[sampler_dict["type"]]
        return self.sampler_list[sampler_index].sample_by_dict(images, sampler_dict)

    def sample_image_by_dict(self, images, sampler_dict):
        # search the sampler index by the type from the sampler dict
        sampler_index = self.sampler_type_ind_dict[sampler_dict["type"]]
        return self.sampler_list[sampler_index].sample_image_by_dict(images, sampler_dict)

    def pack_sampler_dict(self, sampler_dict):
        sampler_index = self.sampler_type_ind_dict[sampler_dict["type"]]
        return self.sampler_list[sampler_index].pack_sampler_dict(sampler_dict)

    def unpack_sampler_dict(self, sampler_dict):
        sampler_index = self.sampler_type_ind_dict[sampler_dict["type"][0]]
        return self.sampler_list[sampler_index].unpack_sampler_dict(sampler_dict)




