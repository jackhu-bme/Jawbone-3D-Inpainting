import torch
import heapq

from collections import defaultdict

# todo: finish this after debugging the sampler and sampler_dict, use this to generate the coordinate embedding for each sampled point
class FourierEmbedder:
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.embed_fns = self.get_embed_fns()
        self.shape_freq_buffer_dict = defaultdict(int)
        self.shape_coords_buffer_dict = defaultdict(None)
        self.buffer_max_size = config.get("buffer_max_size", 10)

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

    @staticmethod
    def create_all_coords(shape):
        H, W, D, B = shape
        single_coords = torch.meshgrid([torch.linspace(-1., 1., steps=H),
                                        torch.linspace(-1., 1., steps=W),
                                        torch.linspace(-1., 1., steps=D)])  # use gpu to significantly speed up the loading of data embeddings
        single_coords = torch.stack(single_coords, -1).permute((3, 0, 1, 2))  # [H, W, D, 3] -> [3, H, W, D]
        all_coords = single_coords.unsqueeze(0).repeat([B, 1, 1, 1, 1])  # [B, c=3, H, W, D]
        return all_coords


    def embed_batch_data(self, batch_shape, sampler_dict, device):
        # when having batch inputs, the input has the same shape across different data,
        # so embedding for single data is enough
        # image shape [H, W, D] which is the same for each element across the batch
        # todo
        B, C, H, W, D = batch_shape
        sampler = sampler_dict["sampler_obj"]
        if self.shape_freq_buffer_dict[(H, W, D, B)] == 0:
            all_coords = self.create_all_coords((H, W, D, B))
            self.shape_freq_buffer_dict[(H, W, D, B)] += 1
            # when the freq is high but the coords is not stored yet, update the coords:
            if (H, W, D, B) in heapq.nlargest(self.buffer_max_size, self.shape_freq_buffer_dict, key=self.shape_freq_buffer_dict.get):
                self.shape_coords_buffer_dict[(H, W, D, B)] = all_coords
                # delete the previous coords in the buffer with the smallest freq if the buffer is full
                if len(self.shape_freq_buffer_dict) > self.buffer_max_size:
                    min_freq_shape = heapq.nsmallest(1, self.shape_freq_buffer_dict, key=self.shape_freq_buffer_dict.get)[0]
                    if min_freq_shape != (H, W, D, B):
                        del self.shape_coords_buffer_dict[min_freq_shape]
        else:
            all_coords = self.shape_coords_buffer_dict[(H, W, D, B)]
            self.shape_freq_buffer_dict[(H, W, D, B)] += 1
        sampled_embeddings = sampler.sample_embedding(all_coords, sampler_dict, self.embed_fns, device)
        return sampled_embeddings

    def embed_image(self, image_shape, sampler_dict):
        device = torch.device("cpu")
        # sent in image shape: (C, H, W, D)
        batch_shape = (1, *image_shape)
        batch_embeddings = self.embed_batch_data(batch_shape, sampler_dict, device)
        image_embeddings = [batch_embedding.squeeze(0) for batch_embedding in batch_embeddings]
        return image_embeddings



    def __call__(self, batch_shape, sampler_dict, device):
        return self.embed_batch_data(batch_shape, sampler_dict, device)