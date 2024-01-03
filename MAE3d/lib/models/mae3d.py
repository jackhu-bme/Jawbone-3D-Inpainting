from matplotlib.pyplot import grid
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

import numpy as np

from ..networks import MAEViTEncoder, MAEViTDecoder

from timm.models.layers.helpers import to_3tuple
from ..networks.patch_embed_layers import PatchEmbed3D

__all__ = ["MAE3D"]

def build_3d_sincos_position_embedding(grid_size, embed_dim, num_tokens=1, temperature=10000.):
    grid_size = to_3tuple(grid_size)
    h, w, d = grid_size
    grid_h = torch.arange(h, dtype=torch.float32)
    grid_w = torch.arange(w, dtype=torch.float32)
    grid_d = torch.arange(d, dtype=torch.float32)

    grid_h, grid_w, grid_d = torch.meshgrid(grid_h, grid_w, grid_d)
    assert embed_dim % 6 == 0, 'Embed dimension must be divisible by 6 for 3D sin-cos position embedding'
    pos_dim = embed_dim // 6
    omega = torch.arange(pos_dim, dtype=torch.float32) / pos_dim
    omega = 1. / (temperature**omega)
    out_h = torch.einsum('m,d->md', [grid_h.flatten(), omega])
    out_w = torch.einsum('m,d->md', [grid_w.flatten(), omega])
    out_d = torch.einsum('m,d->md', [grid_d.flatten(), omega])
    pos_emb = torch.cat([torch.sin(out_h), torch.cos(out_h), torch.sin(out_w), torch.cos(out_w), torch.sin(out_d), torch.cos(out_d)], dim=1)[None, :, :]

    assert num_tokens == 0 or num_tokens == 1, "Number of tokens must be of 0 or 1"
    if num_tokens == 0:
        pos_embed = nn.Parameter(pos_emb)
    else:
        pe_token = torch.zeros([1, 1, embed_dim], dtype=torch.float32)
        pos_embed = nn.Parameter(torch.cat([pe_token, pos_emb], dim=1))
    pos_embed.requires_grad = False
    return pos_embed

def build_perceptron_position_embedding(grid_size, embed_dim, num_tokens=1):
    pos_emb = torch.rand([1, np.prod(grid_size), embed_dim])
    nn.init.normal_(pos_emb, std=.02)

    assert num_tokens == 1 or num_tokens == 0, "Number of tokens must be of 0 or 1"
    if num_tokens == 1:
        pe_token = torch.zeros([1, 1, embed_dim], dtype=torch.float32)
        pos_embed = nn.Parameter(torch.cat([pe_token, pos_emb], dim=1))
    else:
        pos_embed = nn.Parameter(pos_emb)
    return pos_embed

def patchify_image(x, patch_size):
    """
    ATTENTION!!!!!!!
    Different from 2D version patchification: The final axis follows the order of [ph, pw, pd, c] instead of [c, ph, pw, pd]
    todo: check this version!
    """
    # patchify input, [B,C,H,W,D] --> [B,C,gh,ph,gw,pw,gd,pd] --> [B,gh*gw*gd,ph*pw*pd*C]
    B, C, H, W, D = x.shape
    patch_size = to_3tuple(patch_size)
    grid_size = (H // patch_size[0], W // patch_size[1], D // patch_size[2])

    x = x.reshape(B, C, grid_size[0], patch_size[0], grid_size[1], patch_size[1], grid_size[2], patch_size[2]) # [B,C,gh,ph,gw,pw,gd,pd]
    x = x.permute(0, 2, 4, 6, 3, 5, 7, 1).reshape(B, np.prod(grid_size), np.prod(patch_size) * C) # [B,gh*gw*gd,ph*pw*pd*C]

    return x

def batched_shuffle_indices(batch_size, length, device):
    """
    Generate random permutations of specified length for batch_size times
    Motivated by https://discuss.pytorch.org/t/batched-shuffling-of-feature-vectors/30188/4
    """
    rand = torch.rand(batch_size, length).to(device)
    batch_perm = rand.argsort(dim=1)
    return batch_perm

def masked_shuffle_indices(mask, device):
    """
    Generate permutations based on the mask of specified length for batch_size=1 times (for single data testing)
    :param mask:
    :param device:
    :return:
    """
    B, L = mask.shape
    assert B == 1, "batch size should be 1 for single data testing"
    # indices = torch.zeros((L,))
    # indices[mask > 0] = 1
    indices = mask.clone()  # L
    indices = indices.to(device)
    batch_perm = indices.argsort(dim=1)
    return batch_perm


class ConfigObject:
    def __init__(self, config_dict):
        for key, value in config_dict.items():
            if isinstance(value, dict):
                # If the value is a dictionary, recursively create a ConfigObject
                setattr(self, key, ConfigObject(value))
            else:
                # Set the attribute for non-dictionary values
                setattr(self, key, value)

def convert_to_config_object(config_dict):
    return ConfigObject(config_dict)

# arch: vit_base
# enc_arch: MAEViTEncoder
# dec_arch: MAEViTDecoder

def build_mae3d(config, mae3d_ckpt_path=None):
    mae3d_model = MAE3D(encoder=MAEViTEncoder,
                        decoder=MAEViTDecoder,
                        args=convert_to_config_object(config))
    if mae3d_ckpt_path is not None and mae3d_ckpt_path != "none":
        mae3d_model.load_state_dict(torch.load(mae3d_ckpt_path, map_location=torch.device('cuda'))['state_dict'])
    else:
        print("No pretrained MAE3D model loaded!")
    return mae3d_model





class MAE3D(nn.Module):
    """ Vision Transformer with support for patch or hybrid CNN input stage
    """
    def __init__(self, 
                 encoder, 
                 decoder, 
                 args):
        super().__init__()
        self.args = args
        self.random_masking = args.random_masking if hasattr(args, 'random_masking') else False
        print(f"random masking: {self.random_masking}")
        input_size = (args.roi_x, args.roi_y, args.roi_z)
        patch_size = to_3tuple(args.patch_size)
        self.input_size = input_size
        self.patch_size = patch_size

        out_chans = args.in_chans * np.prod(self.patch_size)
        self.out_chans = out_chans

        grid_size = []
        for in_size, pa_size in zip(input_size, patch_size):
            assert in_size % pa_size == 0, "input size and patch size are not proper"
            grid_size.append(in_size // pa_size)
        self.grid_size = grid_size

        # build positional encoding for encoder and decoder
        if args.pos_embed_type == 'sincos':
            with torch.no_grad():
                self.encoder_pos_embed = build_3d_sincos_position_embedding(grid_size, 
                                                                            args.encoder_embed_dim, 
                                                                            num_tokens=0)
                self.decoder_pos_embed = build_3d_sincos_position_embedding(grid_size, 
                                                                            args.decoder_embed_dim, 
                                                                            num_tokens=0)
        elif args.pos_embed_type == 'perceptron':
            self.encoder_pos_embed = build_perceptron_position_embedding(grid_size,
                                                                        args.encoder_embed_dim,
                                                                        num_tokens=0)
            with torch.no_grad():
                self.decoder_pos_embed = build_3d_sincos_position_embedding(grid_size, 
                                                                            args.decoder_embed_dim, 
                                                                            num_tokens=0)

        # build encoder and decoder
        from ..networks import patch_embed_layers
        embed_layer = getattr(patch_embed_layers, args.patchembed)
        self.encoder = encoder(patch_size=patch_size,
                               in_chans=args.in_chans,
                               embed_dim=args.encoder_embed_dim,
                               depth=args.encoder_depth,
                               num_heads=args.encoder_num_heads,
                               embed_layer=embed_layer)
        self.decoder = decoder(patch_size=patch_size,
                               num_classes=out_chans,
                               embed_dim=args.decoder_embed_dim,
                               depth=args.decoder_depth,
                               num_heads=args.decoder_num_heads,
                               mask_decoder = args.mask_decoder)

        self.encoder_to_decoder = nn.Linear(args.encoder_embed_dim, args.decoder_embed_dim, bias=True)

        self.mask_token = nn.Parameter(torch.zeros(1, 1, args.decoder_embed_dim))

        self.patch_norm = nn.LayerNorm(normalized_shape=(out_chans,), eps=1e-6, elementwise_affine=False)

        self.criterion = nn.MSELoss()

        # initialize encoder_to_decoder and mask token
        nn.init.xavier_uniform_(self.encoder_to_decoder.weight)
        nn.init.normal_(self.mask_token, std=.02)


    def gen_shuffle_indices(self, batch_size, length, device, mask=None, random_masking=False, training=True):
        """
        random_masking: whether to use the random masking patches in the original MAE code
        not_random_masking: to use th segmentation mask provided and do the masking
            when training: provided mask + random blocks -> until the mask ratio
            when testing: provided mask only
        """
        if random_masking:
            rand = torch.rand(batch_size, length).to(device)
            ids_shuffle = rand.argsort(dim=1)
            ids_unshuffle = ids_shuffle.argsort(dim=1)
            return ids_shuffle, ids_unshuffle
        else:
            if training:
                # mask shape: B, L
                noise = torch.rand(batch_size, length, device=device)  # noise in [0, 1]
                # make noise with mask in largest 1
                noise = torch.clamp(noise + mask, 0.0, 1.0)
                # sort noise for each sample
                ids_shuffle = torch.argsort(noise, dim=1)
                ids_unshuffle = ids_shuffle.argsort(dim=1)
                return ids_shuffle, ids_unshuffle
            else:
                B, L = mask.shape
                assert B == 1, "batch size should be 1 for single data testing"
                # indices = torch.zeros((L,))
                # indices[mask > 0] = 1
                indices = mask.clone()  # L
                indices = indices.to(device)
                ids_shuffle = indices.argsort(dim=1)
                ids_unshuffle = ids_shuffle.argsort(dim=1)
                return ids_shuffle, ids_unshuffle

    def forward(self, x, mask=None, return_image=False):
        args = self.args
        batch_size = x.size(0)
        in_chans = x.size(1)
        assert in_chans == args.in_chans
        out_chans = self.out_chans
        B, C, H, W, D = x.shape

        patch_size = to_3tuple(self.patch_size)
        grid_size = (H // patch_size[0], W // patch_size[1], D // patch_size[2])

        x = patchify_image(x, self.patch_size) # [B,gh*gw*gd,ph*pw*pd*C]

        # compute length for selected and masked
        length = np.prod(self.grid_size)
        sel_length = int(length * (1 - args.mask_ratio))
        msk_length = length - sel_length

        # generate batched shuffle indices

        if self.random_masking:
            shuffle_indices, unshuffle_indices = self.gen_shuffle_indices(batch_size, length, device=x.device, mask=mask, random_masking=self.random_masking, training=True)
            # the two things are equal
        else:
            N, L, D = x.shape  # batch, length, dim
            assert mask is not None, "mask should be provided for non-random masking"
            mask = F.interpolate(mask, size=[grid_size[0], grid_size[1], grid_size[2]],
                                 mode='area')  # mask shape:B, 1, H//ph, W//pw, D//pd
            # mask_small = mask.clone()
            mask[mask > 0] = 1

            if mask.shape[0] != N:
                print(f"this situation of mask.shape[0]:{mask.shape[0]} != N:{N} should only happen in end of epoch")
                mask = mask[:N, :, :, :, :]

            mask = mask.reshape(N, L)
            shuffle_indices, unshuffle_indices = self.gen_shuffle_indices(batch_size, length, device=x.device, mask=mask, random_masking=self.random_masking, training=True)

        # select and mask the input patches
        shuffled_x = x.gather(dim=1, index=shuffle_indices[:, :, None].expand(-1, -1, out_chans))
        # when training the fixed number of sel_length patches is seen, no matter whether we use random masking or not
        sel_x = shuffled_x[:, :sel_length, :]
        msk_x = shuffled_x[:, -msk_length:, :]
        # select and mask the indices
        # shuffle_indices = F.pad(shuffle_indices + 1, pad=(1, 0), mode='constant', value=0)
        sel_indices = shuffle_indices[:, :sel_length]
        # msk_indices = shuffle_indices[:, -msk_length:]

        # select the position embedings accordingly
        sel_encoder_pos_embed = self.encoder_pos_embed.expand(batch_size, -1, -1).gather(dim=1, index=sel_indices[:, :, None].expand(-1, -1, args.encoder_embed_dim))

        # forward encoder & proj to decoder dimension
        sel_x = self.encoder(sel_x, sel_encoder_pos_embed)
        sel_x = self.encoder_to_decoder(sel_x)

        # combine the selected tokens and mask tokens in the shuffled order
        all_x = torch.cat([sel_x, self.mask_token.expand(batch_size, msk_length, -1)], dim=1)
        # shuffle all the decoder positional encoding
        shuffled_decoder_pos_embed = self.decoder_pos_embed.expand(batch_size, -1, -1).gather(dim=1, index=shuffle_indices[:, :, None].expand(-1, -1, args.decoder_embed_dim))
        # add the shuffled positional embedings to encoder output tokens
        all_x[:, 1:, :] += shuffled_decoder_pos_embed
        # all_x = all_x + shuffled_decoder_pos_embed

        # forward decoder
        all_x = self.decoder(all_x)

        B, L_sel_1, D = all_x.shape

        msk_tag = torch.cat([torch.ones((B, sel_length + 1, D)).to(x.device), torch.zeros((B, msk_length, D)).to(x.device)], dim=1)

        # loss
        # loss = self.criterion(input=all_x[:, -msk_length:, :], target=self.patch_norm(msk_x.detach()))
        loss = self.criterion(input=all_x[:, -msk_length:, :], target=msk_x.detach())

        if return_image:
            # unshuffled all the tokens
            masked_x = torch.cat([shuffled_x[:, :sel_length, :], 0. * torch.ones(batch_size, msk_length, out_chans).to(x.device)], dim=1).gather(dim=1, index=unshuffle_indices[:, :, None].expand(-1, -1, out_chans))
            recon = all_x[:, 1:, :].gather(dim=1, index=unshuffle_indices[:, :, None].expand(-1, -1, out_chans))
            # recon = recon * (x.var(dim=-1, unbiased=True, keepdim=True).sqrt() + 1e-6) + x.mean(dim=-1, keepdim=True)
            mask_ori = msk_tag[:, 1:, :].gather(dim=1, index=unshuffle_indices[:, :, None].expand(-1, -1, out_chans))
            combined = recon * (1 - mask_ori) + x * mask_ori
            return loss, x.detach(), recon.detach(), masked_x.detach(), combined.detach()
        else:
            return loss

    # def forward_with_mask(self, x, mask, return_image=True):
    #     """
    #
    #     :param x: original input 3d batch image, B, C, H, W, D
    #     :param mask: 3d mask with the same size as x, B, C=1, H, W, D
    #     :param return_image: whether convert to image, todo: not used yet, check the use after this function completed
    #     :return:
    #     """
    #
    #     # for testing with given 3d mask (not used in training)
    #     args = self.args
    #     batch_size = x.size(0)
    #     in_chans = x.size(1)
    #     assert in_chans == args.in_chans
    #     out_chans = self.out_chans  # 32768 = 32**3 = patch_size[0] * patch_size[1] * patch_size[2]
    #     B, C, H, W, D = x.shape
    #     patch_size = to_3tuple(self.patch_size)
    #     grid_size = (H // patch_size[0], W // patch_size[1], D // patch_size[2])
    #     x = patchify_image(x, self.patch_size)  # [B,gh*gw*gd,ph*pw*pd*C]
    #     patch_ori_x = x.clone()
    #     N, L, D = x.shape  # batch, length, dim
    #
    #     mask = F.interpolate(mask, size=[grid_size[0], grid_size[1], grid_size[2]], mode='area')  # mask shape:B, 1, H//ph, W//pw, D//pd
    #     mask[mask > 0] = 1  # [B,1,H//ph,W//pw,D//pd]
    #
    #     mask = mask.reshape(N, L)  # [N, L]
    #
    #     # replace the masked area in x with self.mask_token, which has shape (1, 1, D)
    #
    #     mask = mask.unsqueeze(-1).repeat((1, 1, D))
    #     mask_token_broad = self.mask_token.repeat((N, L, 1))
    #
    #     masked_x = x.clone()
    #
    #     masked_x[mask > 0] = mask_token_broad[mask > 0]
    #
    #     encoder_pos_embed = self.encoder_pos_embed.expand(batch_size, -1, -1)
    #     # expanded pos embed: (B=1, L=1500, D=768). L = gh*gw*gd = 15*10*10 = 1500
    #
    #     masked_x = self.encoder.forward(masked_x, encoder_pos_embed)
    #
    #     masked_x = self.encoder_to_decoder(masked_x)
    #
    #     # add pos embed
    #     decoder_pos_embed = self.decoder_pos_embed.expand(batch_size, -1, -1)
    #     masked_x = masked_x + decoder_pos_embed
    #
    #     # apply Transformer blocks
    #     recon = self.decoder.forward(masked_x)
    #
    #     # the unpatchfy process will be done in the final test_single_data function, not here
    #     if return_image:
    #         masked = torch.tensor(0.) * mask + patch_ori_x * (1 - mask)
    #         return patch_ori_x.detach(), masked.detach(), recon.detach()
    #     else:
    #         return recon.detach()

    #   backup of previous implemented version, seemingly bug exists which might cause masked area original data leaking


    def forward_with_mask(self, x, mask, return_image=True):
        """

        :param x: original input 3d batch image, B, C, H, W, D
        :param mask: 3d mask with the same size as x, B, C=1, H, W, D
        :param return_image: whether convert to image, todo: not used yet, check the use after this function completed
        :return:
        """

        # for testing with given 3d mask (not used in training)
        args = self.args
        batch_size = x.size(0)
        in_chans = x.size(1)
        assert in_chans == args.in_chans
        out_chans = self.out_chans  # 32768 = 32**3 = patch_size[0] * patch_size[1] * patch_size[2]
        B, C, H, W, D = x.shape
        patch_size = to_3tuple(self.patch_size)
        grid_size = (H // patch_size[0], W // patch_size[1], D // patch_size[2])
        x = patchify_image(x, self.patch_size)  # [B,gh*gw*gd,ph*pw*pd*C]
        patch_ori_x = x.clone()
        N, L, D = x.shape  # batch, length, dim

        mask = F.interpolate(mask, size=[grid_size[0], grid_size[1], grid_size[2]], mode='area')  # mask shape:B, 1, H//ph, W//pw, D//pd
        mask_small = mask.clone()
        mask[mask > 0] = 1  # [B,1,H//ph,W//pw,D//pd]
        mask_small[mask_small < 1] = 0

        mask = mask.reshape(N, L).unsqueeze(1).unsqueeze(1)  # [N, 1, 1, L]

        encoder_pos_embed = self.encoder_pos_embed.expand(batch_size, -1, -1)
        # expanded pos embed: (B=1, L=1500, D=768). L = gh*gw*gd = 15*10*10 = 1500

        # todo: no x += encoder_pos_embed here, check whether this is correct

        x = self.encoder.forward_with_mask(x, mask, encoder_pos_embed)

        x = self.encoder_to_decoder(x)

        N, L, D = x.shape  # batch, length, dim
        mask = mask.squeeze(1).squeeze(1).unsqueeze(-1)  # N, L, 1
        # append mask tokens to sequence
        x = x * (1 - mask) + self.mask_token.repeat(N, L, 1) * mask

        # add pos embed
        decoder_pos_embed = self.decoder_pos_embed.expand(batch_size, -1, -1)
        x = x + decoder_pos_embed

        # apply Transformer blocks
        x = self.decoder.forward_with_mask(x, mask)

        # the unpatchfy process will be done in the final test_single_data function, not here
        if return_image:
            masked = torch.tensor(0.) * mask + patch_ori_x * (1 - mask)
            # todo: check whether this norm process is OK, maybe not needed or cause error when testing on patient data, why the norm is changed, to check
            # recon = x * (patch_ori_x.var(dim=-1, unbiased=True, keepdim=True).sqrt() + 1e-6) + patch_ori_x.mean(dim=-1, keepdim=True)
            recon = x
            return patch_ori_x.detach(), masked.detach(), recon.detach()
        else:
            return x.detach()

    def forward_single_data(self, x, mask, return_image=True):
        """

        :param x: original input 3d batch image, B, C, H, W, D, B=1 as single data
        :param mask: 3d mask with the same size as x, B, C=1, H, W, D, B=1 as single data
        :param return_image: whether convert to image, todo: not used yet, check the use after this function completed
        :return:
        """

        # for testing with given 3d mask (not used in training)
        args = self.args
        batch_size = x.size(0)
        assert batch_size == 1, "batch size should be 1 for single data testing"
        in_chans = x.size(1)
        assert in_chans == args.in_chans
        out_chans = self.out_chans
        B, C, H, W, D = x.shape
        patch_size = to_3tuple(self.patch_size)
        grid_size = (H // patch_size[0], W // patch_size[1], D // patch_size[2])
        x = patchify_image(x, self.patch_size)

        patch_ori_x = x.clone()
        N, L, D = x.shape  # batch, length, dim # attention: D is changed, and this implementation is ugly

        mask = F.interpolate(mask, size=[grid_size[0], grid_size[1], grid_size[2]],
                             mode='area')  # mask shape:B, 1, H//ph, W//pw, D//pd
        # mask_small = mask.clone()
        mask[mask > 0] = 1

        mask = mask.reshape(N, L)

        # sort according to the mask, the mask area is set as 1, and the unmasked area as 0, so the masked area will be sorted to the front

        mask_shuffle_indices = masked_shuffle_indices(mask, device=x.device)

        mask_unshuffle_indices = mask_shuffle_indices.argsort(dim=1)

        shuffled_x = x.gather(dim=1, index=mask_shuffle_indices[:, :, None].expand(-1, -1, out_chans))

        msk_length = int(mask.sum())
        sel_length = L - msk_length

        sel_x = shuffled_x[:, :sel_length, :]
        msk_x = shuffled_x[:, -msk_length:, :]

        sel_indices = mask_shuffle_indices[:, :sel_length]

        sel_encoder_pos_embed = self.encoder_pos_embed.expand(batch_size, -1, -1).gather(dim=1, index=sel_indices[:, :, None].expand(-1, -1, args.encoder_embed_dim))

        # forward encoder & proj to decoder dimension
        sel_x = self.encoder(sel_x, sel_encoder_pos_embed)
        sel_x = self.encoder_to_decoder(sel_x)

        # combine the selected tokens and mask tokens in the shuffled order
        all_x = torch.cat([sel_x, self.mask_token.expand(batch_size, msk_length, -1)], dim=1)
        # shuffle all the decoder positional encoding
        shuffled_decoder_pos_embed = self.decoder_pos_embed.expand(batch_size, -1, -1).gather(dim=1, index=mask_shuffle_indices[:, :, None].expand(-1, -1, args.decoder_embed_dim))
        # add the shuffled positional embedings to encoder output tokens
        all_x[:, 1:, :] += shuffled_decoder_pos_embed   # todo: check the class tokens
        # all_x = all_x + shuffled_decoder_pos_embed

        # forward decoder
        all_x = self.decoder(all_x)

        msk_tag = torch.cat([torch.ones((B, sel_length + 1, D)).to(x.device), torch.zeros((B, msk_length, D)).to(x.device)], dim=1)


        # unshuffled all the tokens
        masked_x = torch.cat([shuffled_x[:, :sel_length, :], 0. * torch.ones(batch_size, msk_length, out_chans).to(x.device)], dim=1).gather(dim=1, index=mask_unshuffle_indices[:, :, None].expand(-1, -1, out_chans))
        recon = all_x[:, 1:, :].gather(dim=1, index=mask_unshuffle_indices[:, :, None].expand(-1, -1, out_chans))
        # recon = recon * (x.var(dim=-1, unbiased=True, keepdim=True).sqrt() + 1e-6) + x.mean(dim=-1, keepdim=True)
        # todo: check the following two lines of code
        mask_ori = msk_tag[:, 1:, :].gather(dim=1, index=mask_unshuffle_indices[:, :, None].expand(-1, -1, out_chans))
        combined = recon * (1 - mask_ori) + x * mask_ori
        if return_image:
            return patch_ori_x.detach(), masked_x.detach(), recon.detach(), combined.detach()
        else:
            return combined.detach()    # todo: check combined or recon is better


    def forward_single_feature(self, x, mask, return_intensity=False):
        """

        :param x: original input 3d batch image, B, C, H, W, D, B=1 as single data
        :param mask: 3d mask with the same size as x, B, C=1, H, W, D, B=1 as single data
        :param return_intensity: whether to return the intensity results
        :return:
        """

        # for testing with given 3d mask (not used in training)
        args = self.args
        batch_size = x.size(0)
        assert batch_size == 1, "batch size should be 1 for single data testing"
        in_chans = x.size(1)
        assert in_chans == args.in_chans
        out_chans = self.out_chans
        B, C, H, W, D_d = x.shape
        patch_size = to_3tuple(self.patch_size)
        grid_size = (H // patch_size[0], W // patch_size[1], D_d // patch_size[2])
        x = patchify_image(x, self.patch_size)

        N, L, D = x.shape  # batch, length, dim

        mask = F.interpolate(mask, size=[grid_size[0], grid_size[1], grid_size[2]],
                             mode='area')  # mask shape:B, 1, H//ph, W//pw, D//pd
        # mask_small = mask.clone()
        mask[mask > 0] = 1

        mask = mask.reshape(N, L)

        # sort according to the mask, the mask area is set as 1, and the unmasked area as 0, so the masked area will be sorted to the front

        mask_shuffle_indices = masked_shuffle_indices(mask, device=x.device)

        mask_unshuffle_indices = mask_shuffle_indices.argsort(dim=1)

        shuffled_x = x.gather(dim=1, index=mask_shuffle_indices[:, :, None].expand(-1, -1, out_chans))

        msk_length = int(mask.sum())
        sel_length = L - msk_length

        sel_x = shuffled_x[:, :sel_length, :]
        msk_x = shuffled_x[:, -msk_length:, :]

        sel_indices = mask_shuffle_indices[:, :sel_length]

        sel_encoder_pos_embed = self.encoder_pos_embed.expand(batch_size, -1, -1).gather(dim=1, index=sel_indices[:, :, None].expand(-1, -1, args.encoder_embed_dim))

        # forward encoder & proj to decoder dimension
        sel_x = self.encoder(sel_x, sel_encoder_pos_embed)
        sel_x = self.encoder_to_decoder(sel_x)

        # combine the selected tokens and mask tokens in the shuffled order
        all_x = torch.cat([sel_x, self.mask_token.expand(batch_size, msk_length, -1)], dim=1)
        # shuffle all the decoder positional encoding
        shuffled_decoder_pos_embed = self.decoder_pos_embed.expand(batch_size, -1, -1).gather(dim=1, index=mask_shuffle_indices[:, :, None].expand(-1, -1, args.decoder_embed_dim))
        # add the shuffled positional embedings to encoder output tokens
        all_x[:, 1:, :] += shuffled_decoder_pos_embed   # todo: check the class tokens
        # all_x = all_x + shuffled_decoder_pos_embed

        # forward decoder
        all_x_feats = self.decoder.forward_features(all_x)

        if return_intensity:
            all_x_intensity = self.decoder.head(all_x_feats)
        else:
            all_x_intensity = None

        _, _, feat_outs = all_x_feats.shape

        # shuffle back
        all_x_feats = all_x_feats[:, 1:, :].gather(dim=1, index=mask_unshuffle_indices[:, :, None].expand(-1, -1, feat_outs))

        all_x_feats = all_x_feats.reshape(N, grid_size[0], grid_size[1], grid_size[2], feat_outs).permute(0, 4, 1, 2, 3).contiguous()


        if return_intensity:
            all_x_intensity = all_x_intensity[:, 1:, :].gather(dim=1, index=mask_unshuffle_indices[:, :, None].expand(-1, -1, out_chans))   # N, L, D_new
            # split D_new into C, patch_size[0], patch_size[1], patch_size[2]
            all_x_intensity = all_x_intensity.reshape(N, grid_size[0], grid_size[1], grid_size[2], C, patch_size[0], patch_size[1], patch_size[2]).permute(0, 4, 1, 5, 2, 6, 3, 7).contiguous()
            # back to original image size
            all_x_intensity = all_x_intensity.reshape(N, C, H, W, D_d)

        if return_intensity:
            return all_x_feats.detach(), all_x_intensity.detach()
        else:
            return all_x_feats.detach()



    # reference mask code from 2d mae
    # def adaptive_random_masking(self, x, mask, mask_ratio):
    #     """
    #     Perform per-sample random masking by per-sample shuffling.
    #     Per-sample shuffling is done by argsort random noise.
    #     x: [N, L, D], sequence
    #     mask: [N, 1, 256, 256]
    #     """
    #     N, L, D = x.shape  # batch, length, dim
    #     s = int(np.sqrt(L))
    #     mask = F.interpolate(mask, size=[s, s], mode='area')
    #     mask[mask > 0] = 1  # [N,1,S,S]
    #     mask = mask.reshape(N, L)  # [N,L]
    #
    #     len_keep = int(L * (1 - mask_ratio))
    #
    #     noise = torch.rand(N, L, device=x.device)  # noise in [0, 1]
    #     # make noise with mask in largest 1
    #     noise = torch.clamp(noise + mask, 0.0, 1.0)
    #
    #     # sort noise for each sample
    #     ids_shuffle = torch.argsort(noise, dim=1)  # ascend: small is keep, large is remove
    #     ids_restore = torch.argsort(ids_shuffle, dim=1)
    #
    #     # keep the first subset
    #     ids_keep = ids_shuffle[:, :len_keep]
    #     x_masked = torch.gather(x, dim=1, index=ids_keep.unsqueeze(-1).repeat(1, 1, D))
    #
    #     # generate the binary mask: 0 is keep, 1 is remove
    #     mask = torch.ones([N, L], device=x.device)
    #     mask[:, :len_keep] = 0
    #     # unshuffle to get the binary mask
    #     mask = torch.gather(mask, dim=1, index=ids_restore)
    #
    #     return x_masked, mask, ids_restore

    def forward_batch_return_feature(self, batch, mae_feature_type="single", fake_forward=False):
        if fake_forward:
            # for debug only!
            if mae_feature_type == "single":
                print(f"fake forwarding mae with a down_sample ratio of 32 for debugging, should be checked!")
                batch["mae_feats"] = F.interpolate(batch["image"], scale_factor=1/32, mode='trilinear', align_corners=True).repeat(1, 384, 1, 1, 1)
                print(f"mae feats shape is {batch['mae_feats'].shape} after fake fake_forward")
            else:
                return NotImplementedError
        else:
            if mae_feature_type == "single":
                # iteratively test single data and then concat
                batch_size = batch["image"].shape[0]
                mae_feats = []
                for i in range(batch_size):
                    mae_feats.append(self.forward_single_feature(batch["image"][i:i+1], batch["mask"][i:i+1], return_intensity=False))
                batch["mae_feats"] = torch.cat(mae_feats, dim=0)
            elif mae_feature_type == "single_with_intensity":
                # iteratively test single data and then concat
                batch_size = batch["image"].shape[0]
                mae_feats = []
                mae_intensities = [] # estimated mae_intensity
                for i in range(batch_size):
                    mae_feat, mae_intensity = self.forward_single_feature(batch["image"][i:i+1], batch["mask"][i:i+1], return_intensity=True)
                    mae_feats.append(mae_feat)
                    mae_intensities.append(mae_intensity)
                batch["mae_feats"] = torch.cat(mae_feats, dim=0)
                batch["mae_intensities"] = torch.cat(mae_intensities, dim=0)
            else:
                return NotImplementedError
        return batch


    # reference code from 2d mae
    #     # embed patches
    #     x = self.patch_embed(x)  # after patch embed: x: (B, L=256, D=768)
    #
    #     # add pos embed w/o cls token
    #     x = x + self.pos_embed
    #     N, L, D = x.shape  # batch, length, dim
    #     s = int(np.sqrt(L))  # s=sqrt(L)=16
    #     # masking: length -> length * mask_ratio
    #     mask = F.interpolate(mask, size=[s, s], mode='area')  # mask shape:B, 1, S=16, S=16
    #     mask_small = mask.clone()
    #     mask[mask > 0] = 1  # [B,1,S,S]
    #     mask_small[mask_small < 1] = 0
    #     mask = mask.reshape(N, L).unsqueeze(1).unsqueeze(1)  # [N,1,1,L=256]
    #
    #     # apply Transformer blocks
    #     for blk in self.blocks:
    #         x, _ = blk(x, mask)
    #     x = self.norm(x)  # N,L,D
    #     mask = mask.squeeze(1).squeeze(1)  # N, L
    #     mask_small = mask_small.reshape(N, L).unsqueeze(1).unsqueeze(1)  # [N,1,1,L]
    #     return x, mask, mask_small

