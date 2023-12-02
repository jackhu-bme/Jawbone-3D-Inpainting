import torch


# todo: finish this after debugging the sampler and sampler_dict, use this to generate the coordinate embedding for each sampled point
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

    def embed_batch_data(self, batch_shape, sampler_dict, device):
        # when having batch inputs, the input has the same shape across different data,
        # so embedding for single data is enough
        # image shape [H, W, D] which is the same for each element across the batch
        # todo
        B, C, H, W, D = batch_shape
        sampler = sampler_dict["sampler_obj"]
        single_coords = torch.meshgrid([torch.linspace(-1., 1., steps=H),
                                     torch.linspace(-1., 1., steps=W),
                                     torch.linspace(-1., 1., steps=D)])  # use gpu to significantly speed up the loading of data embeddings
        single_coords = torch.stack(single_coords, -1).permute((3, 0, 1, 2))  # [H, W, D, 3] -> [3, H, W, D]
        all_coords = single_coords.unsqueeze(0).repeat([B, 1, 1, 1, 1])  # [B, c=3, H, W, D]
        sampled_embeddings = sampler.sample_embedding(all_coords, sampler_dict, self.embed_fns, device)
        return sampled_embeddings


    def __call__(self, batch_shape, sampler_dict, device):
        return self.embed_batch_data(batch_shape, sampler_dict, device)