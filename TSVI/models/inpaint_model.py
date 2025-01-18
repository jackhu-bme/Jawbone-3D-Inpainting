import os
import copy

import numpy as np
import pytorch_lightning as pl
import torch

import torch.nn.functional as F
from torch.optim.lr_scheduler import LambdaLR

from itertools import chain

from ..networks.losses import (generator_loss, feature_matching_loss, discriminator_real_loss,
                               discriminator_fake_loss)
from ..networks.pcp import ResNetPL
from ..networks.sampler import SliceSampler

import warnings

import wandb

import torchvision

import monai.data.nifti_saver as nifti_saver


def add_prefix_to_keys(dct, prefix):
    return {prefix + k: v for k, v in dct.items()}


def get_lr_milestone_decay_with_warmup(optimizer, num_warmup_steps, milestone_steps, gamma, last_epoch=-1):
    def lr_lambda(current_step):
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        else:
            lr_weight = 1.0
            for ms in milestone_steps:
                if ms < current_step:
                    lr_weight *= gamma
        return lr_weight

    return LambdaLR(optimizer, lr_lambda, last_epoch)


def add_suffix_to_name(name, suffix):
    return name.split(".")[0] + suffix + ".nii.gz"


class Inpaint3DModel(pl.LightningModule):
    def __init__(self, model_dict, config, out_path):
        super().__init__()
        self.automatic_optimization = False  # enable manual optimization in pytorch_lightning for GAN training
        self.mae = model_dict["mae"]
        self.G = model_dict["generator"]
        self.G_ema = None
        self.D = model_dict["discriminator"]
        self.config = config["model"]
        self.return_list = getattr(self.D, "use_spectral_norm", False) and self.config["Discriminator"][
            "return_list"]  # when use the spectral norm, the loss are backward one by one
        self.mae_config = self.config["PretrainedMAE3D"]
        self.out_path = out_path
        self.sample_path = os.path.join(self.out_path, "samples")
        self.sample_period = self.config["Options"]["sample_period"]
        self.eval_path = os.path.join(self.out_path, "validation")
        self.model_path = os.path.join(self.out_path, "models")

        self.debug_representation = self.config.get("debug_representation", False)

        os.makedirs(self.sample_path, exist_ok=True)
        os.makedirs(self.eval_path, exist_ok=True)
        os.makedirs(self.model_path, exist_ok=True)

        self.num_outs = self.config["Generator"]["MLPDecoder"]["num_outs"]

        self.sampled_gen_img_list = None  # just used as buffer for storing gen image for training
        self.sampled_image_list = None  # just used as buffer for storing sampled image for training
        self.multi_view_mask_list = None  # just used as buffer for storing multi-view sampled mask for training
        self.sampled_coord_embeddings = None  # just used as buffer for storing sampled coord embeddings for training
        self.sampler_dict = None  # just used as buffer for storing sampler dict for training

        # adv loss
        self.loss_config = self.config['Loss']
        self.adv_loss_config = self.loss_config['adv']

        # pcp loss
        # if self.loss_config.get("pcp", {"weight": 0})['weight'] > 0:
        pcp_loss_config = self.loss_config['pcp'].copy()
        self.loss_pcp = ResNetPL(**pcp_loss_config).to(self.device)

        self.g_opt_state = None
        self.d_opt_state = None

        self.ema_config = self.config['Options']['ema']

        self.N_accumulate = self.config["Options"].get("N_accumulate", 1)

        self.saver = nifti_saver.NiftiSaver(output_dir=self.eval_path, output_postfix="", separate_folder=False)

        self.validation_step_outputs = []

        self.validation_epochs = 0

        self.validation_save_img_freq = self.config["Options"].get("validation_save_img_freq", 10)

    def add_info_in_batch(self, batch):
        """
        add the image shape info and the device in the batch, [B, C, H, W, D]
        plus, mask the image for the masked region
        :return: batch with image_shape info, [B, C, H, W, D] as batch_shape, [H, W, D] as image_shape
        """
        assert "image" in batch.keys()
        batch_shape = batch["image"].shape
        batch["batch_shape"] = batch_shape
        batch["image_shape"] = batch_shape[2:]
        batch["device"] = batch["image"].device
        if self.debug_representation:
            batch["mask"] *= 0  # masking non area!
        batch["masked_image"] = batch["image"] * (1 - batch["mask"])
        return batch

    def run_G(self, items):
        """
        run the generator for the given batch
        :param items:
        :return:
        """
        # todo: check the sample progress
        out_list = self.G.forward_fast(items)
        sampled_image_list = items["sampled_image_list"]
        sampled_mask_list = items["sampled_mask_list"]
        combined_out_list = []
        for out, sampled_image, sampled_mask in zip(out_list, sampled_image_list, sampled_mask_list):
            combined_out = sampled_image * (1 - sampled_mask) + out * sampled_mask
            combined_out_list.append(combined_out)
        return combined_out_list, out_list

    @staticmethod
    def gen_permute_params(total_dims, slice_dim,
                           save_dim_num=1):  # the fist dim (batch dim) be saved in the first place
        all_dim_list = list(range(total_dims))  # [0, 1, 2, 3, 4]
        dims_before_list = all_dim_list[save_dim_num: slice_dim]  # [1] for slice_dim = 2
        dims_after_list = all_dim_list[slice_dim + 1:]  # [3, 4] for slice_dim = 2
        new_order = list(range(save_dim_num)) + [slice_dim, ] + dims_before_list + dims_after_list  # [0, 2, 1, 3, 4]
        # return as a tuple
        return tuple(new_order)

    def permute_multi_view(self, mask_list, slice_dims=(2, 3, 4)):
        permuted_mask_list = []
        for mask, slice_dim in zip(mask_list, slice_dims):
            permute_params = self.gen_permute_params(total_dims=5, slice_dim=slice_dim)
            mask = mask.permute(permute_params)
            # reshape to (B * slice_dim, C, h, w)
            B, slice_dim, C, h, w = mask.shape
            mask = mask.reshape(B * slice_dim, C, h, w)
            permuted_mask_list.append(mask)
        return permuted_mask_list

    @staticmethod
    def check_if_actual_slices(sampler_dict):
        sampler_type = sampler_dict["type"]
        if sampler_type == "SliceSampler":
            return True
        elif sampler_type == "Patch3DSampler":
            return False
        elif sampler_type == "LowRes3DSampler":
            return False
        else:
            raise NotImplementedError

    def sample_G(self, items):
        # the batch contained mae feature maps in items["mae_feats"]
        torch.cuda.empty_cache()
        _, sampled_gen_out_list = self.run_G(items)
        # split the return into gen_img_list and gen_unc_list
        if sampled_gen_out_list[0].shape[1] >= 2:
            sampled_gen_img_list = [out[:, 0:1, :, :, :] for out in sampled_gen_out_list]
            sampled_gen_unc_list = [out[:, 1:2, :, :, :] for out in sampled_gen_out_list]
        else:
            sampled_gen_img_list = sampled_gen_out_list
            sampled_gen_unc_list = [None, ] * len(sampled_gen_img_list)
        sampled_mask_list = items["sampled_mask_list"]
        # sampled image/mask has shape: (B * slice_dim, C, h_0, w_0) * 3; h0, w0 is the original slice/patch size of the image except for the "slice_dim"
        self.sampled_gen_img_list = sampled_gen_img_list  # this way of storing gen image is ugly, todo: find a better way
        self.sampled_image_list, sampled_image_list = items["sampled_image_list"], items["sampled_image_list"]
        self.sampled_coord_embeddings, sampled_coord_embeddings = items["sampled_coord_embeddings"], items[
            "sampled_coord_embeddings"]
        self.sampler_dict, sampler_dict = items["sampler_dict"], items["sampler_dict"]
        gen_logits_list, gen_feats_list = self.D(sampled_gen_img_list, input_type=sampler_dict["type"],
                                                 coords=sampled_coord_embeddings, masked_img=items["masked_image"],
                                                 sampler_dict=sampler_dict, mask=items["mask"])
        # for gen_logits_list, is a 3-element list, contain [axial_logits, coronal_logits, sagittal_logits]
        # for each logits, is a tensor with shape (B * slice_dim, C, h_6, w_6)
        # for gen_feats list, is a 3-element list of list, contain [axial_feats_list, coronal_feats_list, sagittal_feats_list]
        #  for each list, is a list for tensors, shapes: (B * slice_dim, C, h_i, w_i) for i in range (1, 6)
        actual_slices = self.check_if_actual_slices(sampler_dict)
        as_patch = self.D.true_3d and not actual_slices
        if not as_patch:
            multi_view_mask_list = self.permute_multi_view(sampled_mask_list)
        else:
            multi_view_mask_list = sampled_mask_list
        self.multi_view_mask_list = multi_view_mask_list
        return sampled_gen_img_list, sampled_image_list, sampled_mask_list, sampled_gen_unc_list, gen_logits_list, gen_feats_list, multi_view_mask_list, actual_slices, as_patch, sampler_dict, sampled_coord_embeddings

    def train_G(self, items, sampled_gen_img_list=None, sampled_image_list=None, sampled_mask_list=None,
                sampled_gen_unc_list=None, gen_logits_list=None, gen_feats_list=None, multi_view_mask_list=None,
                actual_slices=None, as_patch=False, sampler_dict=None, sampled_coord_embeddings=None):
        loss_dict = dict()
        log_dict_g = dict()
        loss_G_all = torch.tensor(0.0, device=items['image'].device)
        adv_gen_loss = generator_loss(discr_fake_pred_list=gen_logits_list, mask_list=multi_view_mask_list,
                                      configs=self.adv_loss_config,
                                      as_patch=as_patch)  # todo: implement this without considering mask
        loss_G_all += adv_gen_loss
        loss_dict['g_fake'] = adv_gen_loss

        # perceptual loss
        if self.loss_config.get("pcp", {"weight": 0})['weight'] > 0:
            pcp_loss = self.loss_pcp.forward_slices_list(sampled_gen_img_list, sampled_image_list,
                                                         actual_slices=actual_slices)
            loss_G_all += pcp_loss
            loss_dict['pcp'] = pcp_loss

        # feature matching
        if self.loss_config['fm']['use_fm'] > 0 and self.loss_config['fm']['weight']:
            _, real_feats_list = self.D(sampled_image_list, input_type=sampler_dict["type"],
                                        coords=sampled_coord_embeddings, masked_img=items["masked_image"],
                                        sampler_dict=sampler_dict, mask=items["mask"])
            fm_loss = feature_matching_loss(gen_feats_list, real_feats_list, multi_view_mask_list,
                                            configs=self.loss_config['fm'], as_patch=as_patch)
            loss_G_all += fm_loss
            loss_dict['fm'] = fm_loss

        # L1 loss
        if self.loss_config['l1']['use_l1']:
            l1_loss_total = 0.
            for sampled_gen_img, sampled_image, sampled_mask, sampled_unc in zip(sampled_gen_img_list,
                                                                                 sampled_image_list,
                                                                                 sampled_mask_list,
                                                                                 sampled_gen_unc_list):
                # directly use l1 loss in the 3d space
                per_pixel_l1 = F.l1_loss(sampled_gen_img, sampled_image, reduction='none')
                if sampled_unc is not None and self.loss_config['l1']['use_unc']:
                    # referred from: https://github.com/Ha0Tang/SelectionGAN/tree/master/selectiongan_v2
                    per_pixel_l1_unc = torch.div(per_pixel_l1, sampled_unc + 1e-8) + torch.log(sampled_unc)
                    # only consider unc in masked area!
                    l1_mask_missing = sampled_mask * self.loss_config['l1']['weight_missing']
                    l1_mask_known = (1 - sampled_mask) * self.loss_config['l1']['weight_known']
                    l1_loss = (l1_mask_missing * per_pixel_l1_unc + l1_mask_known * per_pixel_l1).mean()
                else:
                    l1_mask = sampled_mask * self.loss_config['l1']['weight_missing'] + (1 - sampled_mask) * \
                              self.loss_config['l1'][
                                  'weight_known']
                    l1_loss = (per_pixel_l1 * l1_mask).mean()
                l1_loss_total += l1_loss
            loss_G_all += l1_loss_total
            loss_dict['l1'] = l1_loss_total
        return loss_G_all, loss_dict, log_dict_g

    def train_D(self, items, do_GP=True, return_list=False):
        log_dict_d = {}  # todo: add more log info in the future
        do_GP = do_GP and self.adv_loss_config['gp_coef'] > 0
        for sampled_image in self.sampled_image_list:
            sampled_image.requires_grad_(do_GP)
        real_logits_list, _ = self.D.forward(self.sampled_image_list, input_type=self.sampler_dict["type"],
                                             coords=self.sampled_coord_embeddings, masked_img=items["masked_image"],
                                             sampler_dict=items["sampler_dict"], mask=items["mask"])
        gen_logits_list, _ = self.D.forward([sampled_gen_img.detach() for sampled_gen_img in self.sampled_gen_img_list],
                                            input_type=self.sampler_dict["type"], coords=self.sampled_coord_embeddings,
                                            masked_img=items["masked_image"], sampler_dict=items["sampler_dict"],
                                            mask=items["mask"])
        dis_real_loss, grad_penalty = discriminator_real_loss(real_batch_list=self.sampled_image_list,
                                                              discr_real_pred_list=real_logits_list,
                                                              gp_coef=self.adv_loss_config['gp_coef'], do_GP=do_GP,
                                                              configs=self.adv_loss_config)
        dis_fake_loss = discriminator_fake_loss(discr_fake_pred_list=gen_logits_list,
                                                mask_list=self.multi_view_mask_list, configs=self.adv_loss_config)
        loss_dict = {'d_real': dis_real_loss, 'd_fake': dis_fake_loss}
        if do_GP:
            grad_penalty = grad_penalty * self.loss_config["Options"]["D_reg_interval"]
            loss_dict['gp'] = grad_penalty
        if return_list:
            loss_D_list = [dis_real_loss, dis_fake_loss, grad_penalty]
            return loss_D_list, loss_dict, log_dict_d
        loss_D_all = dis_real_loss + dis_fake_loss + grad_penalty
        return loss_D_all, loss_dict, log_dict_d

    @staticmethod
    def combine_g_d_loss_dict(loss_dict_g, loss_dict_d, log_dict_g=None, log_dict_d=None):
        # assert on overlap in keys between two dict
        assert len(set(loss_dict_g.keys()).intersection(set(loss_dict_d.keys()))) == 0
        combined_dict = loss_dict_g.copy()
        combined_dict.update(loss_dict_d)
        if log_dict_g is not None:
            combined_dict.update(log_dict_g)
        if log_dict_d is not None:
            combined_dict.update(log_dict_d)
        return combined_dict

    @staticmethod
    def sub_sample(batch, sub_sample_size):
        data_key_list = ["image", "mask"]
        info_key_list = ["image_meta_dict", "mask_meta_dict"]
        for data_key in data_key_list:
            batch[data_key] = batch[data_key][:sub_sample_size]
        for info_key in info_key_list:
            ori_info_dict = batch[info_key]
            new_info_dict = {}
            for key in ori_info_dict.keys():
                new_info_dict[key] = ori_info_dict[key][:sub_sample_size]
            batch[info_key] = new_info_dict
        return batch

    def _sample(self, batch, ratio_tuple=(0.5,), sub_sample_size=1):
        """
        sample intermediate training results for visualization, use slice sampler as default
        :param batch: training batches
        :param ratio_tuple:
        :return: sampled_index/shape[i] in each view, i = 2, 3, 4
        """
        B, C, H, W, D = batch["image"].shape
        if sub_sample_size != B:
            ori_batch = copy.deepcopy(batch)
            batch = self.sub_sample(ori_batch, sub_sample_size=sub_sample_size)
            B = sub_sample_size
        batch = self.add_info_in_batch(batch)
        # create sampler dict
        batch_shape = (B, C, H, W, D)
        axial_indexes = [int(H * ratio) - 1 for ratio in ratio_tuple]
        coronal_indexes = [int(W * ratio) - 1 for ratio in ratio_tuple]
        sagittal_indexes = [int(D * ratio) - 1 for ratio in ratio_tuple]
        # repeat and turn into tensor with shape (B, len(ratio_tuple))
        axial_indexes = torch.tensor(axial_indexes).repeat(B, 1)
        coronal_indexes = torch.tensor(coronal_indexes).repeat(B, 1)
        sagittal_indexes = torch.tensor(sagittal_indexes).repeat(B, 1)
        sampler_config = {"n_layers_each_view": [len(ratio_tuple), ] * 3, }
        sampler = SliceSampler(sampler_config)
        sampler_dict = {"sampler_obj": sampler, "type": "SliceSampler", "axial_indexes": axial_indexes,
                        "coronal_indexes": coronal_indexes, "sagittal_indexes": sagittal_indexes,
                        "batch_shape": batch_shape, "image_shape": batch_shape[2:]}
        # forward
        with torch.no_grad():
            batch = self.mae.forward_batch_return_feature(batch, mae_feature_type=self.mae_config["mae_feature_type"],
                                                          fake_forward=self.mae_config["debug_without_mae"])
        self.G.eval()
        out_list, sampler_dict, sampled_coord_embeddings = self.G.forward_sub_batch(batch, sampler_dict=sampler_dict)
        if out_list[0].shape[1] >= 2:
            print(
                f"When visualizing, the output has {out_list[0].shape[1]} channels, split the first channel as the out, the second as uncertainty")
            # split the first channel as the out, the second as uncertainty
            unc_list = [out[:, 1:2, :, :, :] for out in out_list]
            out_list = [out[:, 0:1, :, :, :] for out in out_list]
        else:
            unc_list = None
        sampler = sampler_dict["sampler_obj"]
        sampled_image_list = sampler.sample_by_dict(batch['image'], sampler_dict)
        sampled_mask_list = sampler.sample_by_dict(batch['mask'], sampler_dict)
        masked_image_list = sampler.sample_by_dict(batch['masked_image'], sampler_dict)
        combined_out_list = []
        for out, sampled_image, sampled_mask in zip(out_list, sampled_image_list, sampled_mask_list):
            combined_out = sampled_image * (1 - sampled_mask) + out * sampled_mask
            combined_out_list.append(combined_out)

        # visualization, wandb log the images
        [image_list, masked_image_list, out_list, combined_out_list] = map(self.post_process_slices,
                                                                           [sampled_image_list, masked_image_list,
                                                                            out_list, combined_out_list])
        if unc_list is not None:
            unc_list = self.post_process_slices(unc_list)
        axial_image_vis_dict, coronal_image_vis_dict, sagittal_image_vis_dict = self.visualize_inpaint_image(image_list,
                                                                                                             masked_image_list,
                                                                                                             out_list,
                                                                                                             combined_out_list,
                                                                                                             unc_list)
        for key in axial_image_vis_dict.keys():
            self.logger.experiment.log(
                {f"axial_{key}": [wandb.Image(axial_image_vis_dict[key], caption=f"axial_{key}")]},
                step=self.global_step)
            self.logger.experiment.log(
                {f"coronal_{key}": [wandb.Image(coronal_image_vis_dict[key], caption=f"coronal_{key}")]},
                step=self.global_step)
            self.logger.experiment.log(
                {f"sagittal_{key}": [wandb.Image(sagittal_image_vis_dict[key], caption=f"sagittal_{key}")]},
                step=self.global_step)
        self.G.train()

    @staticmethod
    def visualize_inpaint_image(image_list, masked_image_list, out_list, combined_out_list, unc_list=None):
        """

        :param image_list: [axial_image_list, coronal_image_list, sagittal_image_list],
        axial_image_list (N=B*n, C, W, D), coronal_image_list (N=B*n, C, H, D), sagittal_image_list (N=B*n, C, H, W)
        :param masked_image_list:
        :param out_list:
        :param combined_out_list:
        :param unc_list: the list of uncertainty, [axial_unc_list, coronal_unc_list, sagittal_unc_list]
        :return:
        """
        axial_vis_list = [image_list[0], masked_image_list[0], out_list[0], combined_out_list[0]]
        coronal_vis_list = [image_list[1], masked_image_list[1], out_list[1], combined_out_list[1]]
        sagittal_vis_list = [image_list[2], masked_image_list[2], out_list[2], combined_out_list[2]]
        if unc_list is not None:
            axial_vis_list.append(unc_list[0])
            coronal_vis_list.append(unc_list[1])
            sagittal_vis_list.append(unc_list[2])
        n_channels = axial_vis_list[0].shape[1]
        if n_channels != 1:
            warnings.warn(f"the number of channels in the image is {n_channels}, only the first channel is visualized")
        axial_vis_img_dict, coronal_vis_img_dict, sagittal_vis_img_dict = {}, {}, {}
        for i in range(n_channels):
            axial_vis_img = torch.cat([axial_vis_list[j][:, i:i + 1, :, :] for j in range(len(axial_vis_list))], dim=3)
            axial_vis_img = torchvision.utils.make_grid(axial_vis_img, nrow=1, padding=0, pad_value=0)
            axial_vis_img_dict[f"channel_{i}"] = axial_vis_img.permute(1, 2, 0).to('cpu', torch.uint8).numpy()
            coronal_vis_img = torch.cat([coronal_vis_list[j][:, i:i + 1, :, :] for j in range(len(coronal_vis_list))],
                                        dim=3)
            coronal_vis_img = torchvision.utils.make_grid(coronal_vis_img, nrow=1, padding=0, pad_value=0)
            coronal_vis_img_dict[f"channel_{i}"] = coronal_vis_img.permute(1, 2, 0).to('cpu', torch.uint8).numpy()
            sagittal_vis_img = torch.cat(
                [sagittal_vis_list[j][:, i:i + 1, :, :] for j in range(len(sagittal_vis_list))], dim=3)
            sagittal_vis_img = torchvision.utils.make_grid(sagittal_vis_img, nrow=1, padding=0, pad_value=0)
            sagittal_vis_img_dict[f"channel_{i}"] = sagittal_vis_img.permute(1, 2, 0).to('cpu', torch.uint8).numpy()
        return axial_vis_img_dict, coronal_vis_img_dict, sagittal_vis_img_dict

    def training_step(self, batch, batch_idx):
        """
        after upgrading to pytorch_lightning >=2.0.0, the optimizer idx is no longer supported
        instead, for GAN training, we have to use the manual optimization method provided by pytorch_lightning
        here is the link for tutorial: https://lightning.ai/docs/pytorch/stable/model/manual_optimization.html
        :param batch: batch["image"]: 3d image with shape (N, C=1, H, W, D); batch["mask"]: 3d mask with shape (N, C=1, H, W, D)
        :param batch_idx: id of batch
        :return:
        """

        # todo: implement the validation sample for visualization in the future, now only sample from training batch
        if self.global_step % self.sample_period == 0:
            self._sample(batch)

        batch = self.add_info_in_batch(batch)

        # unpack the info in batch, and this batch is only used for training, so this is the same config/setting with self.G.train_sampler
        batch["sampler_dict"] = self.G.train_sampler.unpack_sampler_dict(batch["sampler_dict"])

        self.mae.eval()

        with torch.no_grad():
            batch = self.mae.forward_batch_return_feature(batch, mae_feature_type=self.mae_config["mae_feature_type"],
                                                          fake_forward=self.mae_config["debug_without_mae"])
            # the type can be single or multiple, and will be used in the generator according to its needed type

        self.G.requires_grad_(False)
        self.D.requires_grad_(True)

        g_opt, d_opt = self.optimizers()
        g_sch, d_sch = self.lr_schedulers()
        all_outs = self.sample_G(batch)

        ##########################
        # Optimize Discriminator #
        ##########################

        # processing 1 or multiple layers in train_D
        loss_d, loss_dict_d, log_dict_d = self.train_D(batch, return_list=self.return_list)

        # how did the pl know the loss_d should use d_opt to optimize? not g_opt?
        # my guess: when config the optimizer, the parameter is given, self.manual_backward, only the d can be optimized when calculating the loss_d
        d_opt.zero_grad()
        if not self.return_list:
            self.manual_backward(loss_d)
        else:
            for loss_d_i in loss_d:
                self.manual_backward(loss_d_i)
        if batch_idx % self.N_accumulate == 0:
            d_opt.step()
            d_sch.step()

        # exit()
        # ######################
        # # Optimize Generator #
        # ######################
        self.G.requires_grad_(True)
        self.D.requires_grad_(False)

        all_outs = self.sample_G(batch)

        loss_g, loss_dict_g, log_dict_g = self.train_G(batch, *all_outs)

        g_opt.zero_grad()
        self.manual_backward(loss_g)
        if batch_idx % self.N_accumulate == 0:
            g_opt.step()
            g_sch.step()

        loss_dict = self.combine_g_d_loss_dict(loss_dict_g, loss_dict_d, log_dict_g, log_dict_d)
        train_loss_dict = add_prefix_to_keys(loss_dict, 'train/')
        self.log_dict(train_loss_dict, sync_dist=True)

    # def on_after_backward(self):
    #     for name, p in self.named_parameters():
    #         if p.grad is not None:
    #             print(f"train {name}")
    #         else:
    #             # pass
    #             print(name)
    #     print("after backward")
    #     exit()

    def get_progress_bar_dict(self):
        # don't show the version number and show the lr of g and d
        items = super().get_progress_bar_dict()
        items.pop("v_num", None)
        if hasattr(self, 'g_lr'):
            items['g_lr'] = self.g_lr  # this is obtained in the training_step_end
        if hasattr(self, 'd_lr'):
            items['d_lr'] = self.d_lr
        items['size'] = self.img_size
        return items

    def reset_ema(self):
        self.G_ema = copy.deepcopy(self.G)

    def ema_update(self):
        with torch.no_grad():
            for p_ema, p in zip(self.G_ema.encoder.parameters(), self.G.encoder.parameters()):
                p_ema.copy_(p.lerp(p_ema, self.ema_config['ema_beta']))
            for p_ema, p in zip(self.G_ema.mlp_decoder.parameters(), self.G.mlp_decoder.parameters()):
                p_ema.copy_(p.lerp(p_ema, self.ema_config['ema_beta']))
            if self.ema_config['ema_update']:
                if 'encoder' in self.ema_config['ema_range']:
                    # copy the encoder part of the generator from G_ema to G
                    for p_ema, p in zip(self.G_ema.encoder.parameters(), self.G.encoder.parameters()):
                        p.copy_(p_ema)
                if 'mlp_decoder' in self.ema_config['ema_range']:
                    # copy the decoder part of the generator from G_ema to G
                    for p_ema, p in zip(self.G_ema.mlp_decoder.parameters(), self.G.mlp_decoder.parameters()):
                        p.copy_(p_ema)

    def on_train_batch_end(self, outputs, batch, batch_idx):
        # todo: implement the eam in the future
        if self.ema_config['use_ema']:
            self.ema_update()

    def save_batch(self, result_tuple, name_tuple):
        for result, name in zip(result_tuple, name_tuple):
            # save each channel
            # single channel img
            if result.shape[0] == 1:
                result = result[0]
                result.meta['filename_or_obj'] = result.meta['filename_or_obj'].replace('.nii.gz', f'{name}.nii.gz')
                self.saver.save(result, meta_data=result.meta)
                # nib.save(result[0], save_path)
            # multi-channel img
            elif result.shape[0] > 1:
                raise NotImplementedError("multi-channel img save is not implemented yet!")

    def cal_metrics(self, batch):
        ori_img = batch['image'].cuda()
        gen_img = batch['outs'].cuda()
        # cal these metrics: l1, pcp loss from each view
        metrics_dict = {}
        # l1 loss
        l1_loss = F.l1_loss(gen_img, ori_img, reduction='mean')
        metrics_dict['l1'] = l1_loss
        # pcp loss when splitting on each dim
        for dim in range(2, 5):
            with torch.no_grad():
                gen_img_tmp = self.loss_pcp.permute_slices(gen_img, slice_dim=dim)
                ori_img_tmp = self.loss_pcp.permute_slices(ori_img, slice_dim=dim)
                # todo: support iterative pcp loss in the future, this can use more ratio of data with a more precise pcp loss estimate
                pcp_loss = self.loss_pcp.forward_slices(gen_img_tmp, ori_img_tmp, convert_channels=True, force_ratio=1.,
                                                        iterative=True, cal_metrics=True)
                metrics_dict[f'pcp_{dim - 2}'] = pcp_loss
        return metrics_dict

    def post_process(self, out: torch.Tensor, a_min, a_max, b_min, b_max, clip=True):
        """
        post-processing for 3d nii image, including intensity scaling and clipping
        also borrowed use when processing the 2d slices
        ATTENTION! the b_min and b_max are the CURRENT min and max of the image
        the a_min, a_max are the min and max of the image after the data transform
        :param out:
        :param a_min: the min of the image after the data transform
        :param a_max: the max of the image after the data transform
        :param b_min: the min of the image before the data transform
        :param b_max: the max of the image before the data transform
        :param clip: if clip the image
        :return:
        """
        out = out.detach().cpu()
        # scale the intensity
        out = (out - b_min) / (b_max - b_min) * (
                    a_max - a_min) + a_min  # this is the reverse operation, using same parameter in data transforms
        if clip:
            out = torch.clamp(out, a_min, a_max)
        return out

    def post_process_slices(self, slice_list, a_min=0., a_max=1., b_min=0, b_max=255):
        """
        post process for 2d slices, including intensity rescaling and clipping
        :param slice_list:
        :param a_min: the current min of the image
        :param a_max: the current max of the image
        :param b_min: the min of the image after the data transform
        :param b_max: the max of the image after the data transform
        :param slice_list:
        :return:
        """
        slice_list = self.permute_multi_view(slice_list)
        # note the use of function "post_process" here, the "a_min" and "a_max" parameters are the min and max of the image after the data transform, so looks like reversed!
        slice_list = [self.post_process(view_slice, a_min=b_min, a_max=b_max, b_min=a_min, b_max=a_max, clip=True) for
                      view_slice in slice_list]
        return slice_list

    def on_validation_epoch_start(self) -> None:
        torch.cuda.empty_cache()
        return super().on_validation_epoch_start()

    def validation_step(self, batch, batch_idx):
        batch = self.add_info_in_batch(batch)
        assert batch["image"].shape[1] == 1, "currently only support single channel image"
        assert batch["image"].shape[0] == 1, "currently only support single image in the batch when validation"
        self.mae.eval()
        self.G.eval()
        self.D.eval()
        with torch.no_grad():
            # todo: check this mae function, make sure the "masked_image" is used as input, not the "image"! avoid the data leaking!
            batch = self.mae.forward_batch_return_feature(batch, mae_feature_type=self.mae_config["mae_feature_type"],
                                                          fake_forward=self.mae_config["debug_without_mae"])
            # the type can be single or multiple, and will be used in the generator according to its needed type
            outs = self.G.forward_test(batch)
            batch['outs'] = outs[:, 0:1, :, :, :]  # select only the first channel
            metric_dict = self.cal_metrics(batch)
            # for saving the generated image, masked image and the original image
            out_processed = self.post_process(outs, **self.config["ValOptions"]["post_process"])
            ori_image_processed = self.post_process(batch['image'], **self.config["ValOptions"]["post_process"])
            masked_image_processed = self.post_process(batch['image'] * (1 - batch['mask']),
                                                       **self.config["ValOptions"]["post_process"])
            result_tuple = (out_processed, ori_image_processed, masked_image_processed)
            name_tuple = (
            f"_gen_step_{self.global_step}", f"_ori_step_{self.global_step}", f"_masked_step_{self.global_step}")
            # todo: calculate the metrics, currently only the l2 distance
            # todo: save folder add the prefix of training step currently
            if self.validation_save_img_freq > 0 and self.validation_epochs % self.validation_save_img_freq == 0:
                self.save_batch(result_tuple, name_tuple)
            self.validation_step_outputs.append(metric_dict)
        return metric_dict

    def on_validation_epoch_end(self):
        # combine the statistics of the validation results
        # cal the mean of each metric
        l1_loss_list = [self.validation_step_outputs[i]['l1'] for i in range(len(self.validation_step_outputs))]
        l1_loss_mean = torch.stack(l1_loss_list).mean()
        pcp_loss_0_list = [self.validation_step_outputs[i]['pcp_0'] for i in range(len(self.validation_step_outputs))]
        pcp_loss_0_mean = torch.stack(pcp_loss_0_list).mean()
        pcp_loss_1_list = [self.validation_step_outputs[i]['pcp_1'] for i in range(len(self.validation_step_outputs))]
        pcp_loss_1_mean = torch.stack(pcp_loss_1_list).mean()
        pcp_loss_2_list = [self.validation_step_outputs[i]['pcp_2'] for i in range(len(self.validation_step_outputs))]
        pcp_loss_2_mean = torch.stack(pcp_loss_2_list).mean()
        # log the metrics
        if self.logger:
            self.log_dict({'val/l1': l1_loss_mean, 'val/pcp_0': pcp_loss_0_mean, 'val/pcp_1': pcp_loss_1_mean,
                           'val/pcp_2': pcp_loss_2_mean}, sync_dist=True)

        # make the networks into train mode after validation
        self.G.train()
        self.D.train()

        self.validation_step_outputs.clear()  # free memory

        self.validation_epochs += 1

    def on_test_epoch_start(self) -> None:
        torch.cuda.empty_cache()
        return super().on_validation_epoch_start()

    def test_step(self, batch, batch_idx):
        batch = self.add_info_in_batch(batch)
        assert batch["image"].shape[1] == 1, "currently only support single channel image"
        assert batch["image"].shape[0] == 1, "currently only support single image in the batch when validation"
        self.mae.eval()
        self.G.eval()
        self.D.eval()
        with torch.no_grad():
            # todo: check this mae function, make sure the "masked_image" is used as input, not the "image"! avoid the data leaking!
            batch = self.mae.forward_batch_return_feature(batch, mae_feature_type=self.mae_config["mae_feature_type"],
                                                          fake_forward=self.mae_config["debug_without_mae"])
            # the type can be single or multiple, and will be used in the generator according to its needed type
            outs = self.G.forward_test(batch)
            batch['outs'] = outs
            # metric_dict = self.cal_metrics(batch)
            # for saving the generated image, masked image and the original image
            out_processed = self.post_process(outs, **self.config["ValOptions"]["post_process"])
            ori_image_processed = self.post_process(batch['image'], **self.config["ValOptions"]["post_process"])
            masked_image_processed = self.post_process(batch['image'] * (1 - batch['mask']),
                                                       **self.config["ValOptions"]["post_process"])
            combined_image = batch['image'].cuda() * (1 - batch['mask'].cuda()) + outs.cuda() * batch['mask'].cuda()
            combined_image_processed = self.post_process(combined_image, **self.config["ValOptions"]["post_process"])
            result_tuple = (out_processed, ori_image_processed, masked_image_processed, combined_image_processed)
            name_tuple = (
            f"_gen_step_{self.global_step}", f"_ori_step_{self.global_step}", f"_masked_step_{self.global_step}",
            f"_combined_step_{self.global_step}")
            # todo: calculate the metrics, currently only the l2 distance
            # todo: save folder add the prefix of training step currently
            # if self.validation_save_img_freq > 0 and self.validation_epochs % self.validation_save_img_freq == 0:
            self.save_batch(result_tuple, name_tuple)
            print(f"finish testing for batch {batch_idx}")
            # self.validation_step_outputs.append(metric_dict)
        # return metric_dict

    # def on_test_epoch_end(self):
    #     return super().on_validation_epoch_end()
    # combine the statistics of the validation results
    # cal the mean of each metric
    # l1_loss_list = [self.validation_step_outputs[i]['l1'] for i in range(len(self.validation_step_outputs))]
    # l1_loss_mean = torch.stack(l1_loss_list).mean()
    # pcp_loss_0_list = [self.validation_step_outputs[i]['pcp_0'] for i in range(len(self.validation_step_outputs))]
    # pcp_loss_0_mean = torch.stack(pcp_loss_0_list).mean()
    # pcp_loss_1_list = [self.validation_step_outputs[i]['pcp_1'] for i in range(len(self.validation_step_outputs))]
    # pcp_loss_1_mean = torch.stack(pcp_loss_1_list).mean()
    # pcp_loss_2_list = [self.validation_step_outputs[i]['pcp_2'] for i in range(len(self.validation_step_outputs))]
    # pcp_loss_2_mean = torch.stack(pcp_loss_2_list).mean()
    # # log the metrics
    # if self.logger:
    #     self.log_dict({'val/l1': l1_loss_mean, 'val/pcp_0': pcp_loss_0_mean, 'val/pcp_1': pcp_loss_1_mean, 'val/pcp_2': pcp_loss_2_mean}, sync_dist=True)
    #
    # # make the networks into train mode after validation
    # self.G.train()
    # self.D.train()
    #
    # self.validation_step_outputs.clear()  # free memory
    #
    # self.validation_epochs += 1

    def configure_optimizers(self):
        opt_args = self.config['Optimizer']
        # g_optimizer = torch.optim.Adam(chain(self.G.encoder.parameters(), self.G.mlp_decoder.parameters()), lr=opt_args['g_opt']['lr'],
        if opt_args['g_opt'].get('type', 'Adam') == 'Adam':
            g_optimizer = torch.optim.Adam(chain(self.G.parameters()), lr=opt_args['g_opt']['lr'],
                                           betas=(opt_args['g_opt']['beta1'], opt_args['g_opt']['beta2']), eps=1e-8)
        # RMSprop
        elif opt_args['g_opt'].get('type', 'Adam') == 'RMSprop':
            g_optimizer = torch.optim.RMSprop(chain(self.G.parameters()), lr=opt_args['g_opt']['lr'],
                                              alpha=opt_args['g_opt']['alpha'])
        else:
            raise NotImplementedError(f"optimizer type {opt_args['g_opt'].get('type', 'Adam')} is not implemented yet!")

        if opt_args['d_opt'].get('type', 'Adam') == 'Adam':
            d_optimizer = torch.optim.Adam(self.D.parameters(), lr=opt_args['d_opt']['lr'],
                                           betas=(opt_args['d_opt']['beta1'], opt_args['d_opt']['beta2']), eps=1e-8)
        elif opt_args['d_opt'].get('type', 'Adam') == 'RMSprop':
            d_optimizer = torch.optim.RMSprop(self.D.parameters(), lr=opt_args['d_opt']['lr'],
                                              alpha=opt_args['d_opt']['alpha'])
        else:
            raise NotImplementedError(f"optimizer type {opt_args['d_opt'].get('type', 'Adam')} is not implemented yet!")

        # load pre-trained opt params
        if self.g_opt_state is not None:
            g_optimizer.load_state_dict(
                self.g_opt_state)  # todo: check if g_opt_state is updated in training, for preparation of resuming training

        if self.d_opt_state is not None:
            d_optimizer.load_state_dict(self.d_opt_state)

        # this is the scheduler for the generator
        # todo: check and reimplement this step strategy in the pytorch lightning 2.0 manual optimization!
        g_sche = get_lr_milestone_decay_with_warmup(g_optimizer, num_warmup_steps=opt_args['warmup_steps'],
                                                    milestone_steps=opt_args['decay_steps'],
                                                    gamma=opt_args['decay_rate'])
        g_sche = {'scheduler': g_sche, 'interval': 'step'}  # called after each training step
        # this is the scheduler for the discriminator
        d_sche = get_lr_milestone_decay_with_warmup(d_optimizer, num_warmup_steps=opt_args['warmup_steps'],
                                                    milestone_steps=opt_args['decay_steps'],
                                                    gamma=opt_args['decay_rate'])
        d_sche = {'scheduler': d_sche, 'interval': 'step'}  # called after each training step
        return [g_optimizer, d_optimizer], [g_sche, d_sche]