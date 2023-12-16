import os
import copy
import pytorch_lightning as pl
import torch

import torch.nn.functional as F
from torch.optim.lr_scheduler import LambdaLR


from ..networks.losses import (generator_loss, feature_matching_loss, discriminator_real_loss,
                               discriminator_fake_loss)
from ..networks.pcp import ResNetPL


import nibabel as nib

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

def add_suffix_to_name_list(name_list, suffix):
    names = [name.split(".")[0] for name in name_list]
    return [name + suffix + ".nii.gz" for name in names]



class Inpaint3DModel(pl.LightningModule):
    def __init__(self, model_dict, config, out_path):
        super().__init__()

        self.automatic_optimization = False  # enable manual optimization in pytorch_lightning for GAN training
        self.mae = model_dict["mae"]
        self.G = model_dict["generator"]
        self.G_ema = None
        self.D = model_dict["discriminator"]
        self.config = config["model"]
        self.mae_config = self.config["PretrainedMAE3D"]
        self.out_path = out_path
        self.sample_path = os.path.join(self.out_path, "samples")
        self.eval_path = os.path.join(self.out_path, "validation")
        self.model_path = os.path.join(self.out_path, "models")

        os.makedirs(self.sample_path, exist_ok=True)
        os.makedirs(self.eval_path, exist_ok=True)
        os.makedirs(self.model_path, exist_ok=True)

        self.num_outs= self.config["Generator"]["MLPDecoder"]["num_outs"]


        self.sampled_gen_img_list = None  # just used as buffer for storing gen image for training
        self.sampled_image_list = None # just used as buffer for storing sampled image for training
        self.multi_view_mask_list = None # just used as buffer for storing multi-view sampled mask for training
        self.sampled_coord_embeddings = None # just used as buffer for storing sampled coord embeddings for training
        self.sampler_dict = None # just used as buffer for storing sampler dict for training

        # adv loss
        self.loss_config = self.config['Loss']
        self.adv_loss_config = self.loss_config['adv']

        # pcp loss
        if self.loss_config.get("pcp", {"weight": 0})['weight'] > 0:
            pcp_loss_config = self.loss_config['pcp'].copy()
            self.loss_pcp = ResNetPL(**pcp_loss_config).to(self.device)
        else:
            self.loss_pcp = None


        self.g_opt_state = None
        self.d_opt_state = None

        self.ema_config = self.config['Options']['ema']

    @staticmethod
    def add_info_in_batch(batch):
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
        batch["masked_image"] = batch["image"] * (1 - batch["mask"])
        return batch

    def run_G(self, items):
        """
        run the generator for the given batch
        :param items:
        :param testing: if true, the sampler in the generator will sample all the features from the encoder
        and use mlp decoder to generate the image of all possible regions
        :return:
        """
        # todo: check the sample progress
        out_list, sampler_dict, sampled_coord_embeddings = self.G.forward(items)
        sampler = sampler_dict["sampler_obj"]
        sampled_image_list = sampler.sample_by_dict(items['image'], sampler_dict)
        sampled_mask_list = sampler.sample_by_dict(items['mask'], sampler_dict)
        combined_out_list = []
        for out, sampled_image, sampled_mask in zip(out_list, sampled_image_list, sampled_mask_list):
            combined_out = sampled_image * (1 - sampled_mask) + out * sampled_mask
            combined_out_list.append(combined_out)
        return combined_out_list, out_list, sampled_image_list, sampled_mask_list, sampler_dict, sampled_coord_embeddings


    def permute_multi_view(self, mask_list, slice_dims=(2, 3, 4)):
        permuted_mask_list = []
        for mask, slice_dim in zip(mask_list, slice_dims):
            permute_params = self.D.gen_permute_params(total_dims=5, slice_dim=slice_dim)
            mask = mask.permute(permute_params)
            # reshape to (B * slice_dim, C, h, w)
            B, slice_dim, C, h, w = mask.shape
            mask = mask.reshape(B * slice_dim, C, h, w)
            permuted_mask_list.append(mask)
        return permuted_mask_list


    def train_G(self, items):
        # the batch contained mae feature maps in items["mae_feats"]
        loss_dict = dict()
        loss_G_all = torch.tensor(0.0, device=items['image'].device)
        _, sampled_gen_img_list, sampled_image_list, sampled_mask_list, sampler_dict, sampled_coord_embeddings = self.run_G(items)
        multi_view_mask_list = self.permute_multi_view(sampled_mask_list)
        # sampled image/mask has shape: (B * slice_dim, C, h_0, w_0) * 3; h0, w0 is the original slice/patch size of the image except for the "slice_dim"
        self.sampled_gen_img_list = sampled_gen_img_list    # this way of storing gen image is ugly, todo: find a better way
        self.sampled_image_list = sampled_image_list
        self.multi_view_mask_list = multi_view_mask_list
        self.sampled_coord_embeddings = sampled_coord_embeddings
        self.sampler_dict = sampler_dict
        gen_logits_list, gen_feats_list = self.D(sampled_gen_img_list, input_type=sampler_dict["type"], coords = sampled_coord_embeddings)
        # for gen_logits_list, is a 3-element list, contain [axial_logits, coronal_logits, sagittal_logits]
        # for each logits, is a tensor with shape (B * slice_dim, C, h_6, w_6)
        # for gen_feats list, is a 3-element list of list, contain [axial_feats_list, coronal_feats_list, sagittal_feats_list]
        #  for each list, is a list for tensors, shapes: (B * slice_dim, C, h_i, w_i) for i in range (1, 6)
        adv_gen_loss = generator_loss(discr_fake_pred_list=gen_logits_list, mask_list=multi_view_mask_list, configs=self.adv_loss_config) # todo: implement this without considering mask
        loss_G_all += adv_gen_loss
        loss_dict['g_fake'] = adv_gen_loss

        # perceptual loss
        if self.loss_pcp is not None:
            pcp_loss = self.loss_pcp.forward_slices_list(sampled_gen_img_list, sampled_image_list)
            loss_G_all += pcp_loss
            loss_dict['pcp'] = pcp_loss

        # feature matching
        if self.loss_config['fm']['weight'] > 0:
            _, real_feats_list = self.D(sampled_image_list, input_type=sampler_dict["type"], coords = sampled_coord_embeddings)
            fm_loss = feature_matching_loss(gen_feats_list, real_feats_list, multi_view_mask_list) * self.loss_config['fm'][
                'weight']   # todo: remove the use of mask in feature matching loss implementation
            loss_G_all += fm_loss
            loss_dict['fm'] = fm_loss

        # L1 loss
        if self.loss_config['l1']['use_l1']:
            l1_loss_total = 0.
            for sampled_gen_img, sampled_image, sampled_mask in zip(sampled_gen_img_list, sampled_image_list,
                                                                    sampled_mask_list): # directly use l1 loss in the 3d space
                per_pixel_l1 = F.l1_loss(sampled_gen_img, sampled_image, reduction='none')
                l1_mask = sampled_mask * self.loss_config['l1']['weight_missing'] + (1 - sampled_mask) * self.loss_config['l1'][
                    'weight_known']
                l1_loss = (per_pixel_l1 * l1_mask).mean()
                l1_loss_total += l1_loss
            loss_G_all += l1_loss_total
            loss_dict['l1'] = l1_loss_total
        return loss_G_all, loss_dict


    def train_D(self, items, do_GP=True):
        for sampled_image in self.sampled_image_list:
            sampled_image.requires_grad_(do_GP)
        real_logits_list, _ = self.D.forward(self.sampled_image_list, input_type=self.sampler_dict["type"], coords=self.sampled_coord_embeddings)
        gen_logits_list, _ = self.D.forward([sampled_gen_img.detach() for sampled_gen_img in self.sampled_gen_img_list], input_type=self.sampler_dict["type"], coords=self.sampled_coord_embeddings)
        dis_real_loss, grad_penalty = discriminator_real_loss(real_batch_list=self.sampled_image_list,
                                                              discr_real_pred_list=real_logits_list,
                                                              gp_coef=self.adv_loss_config['gp_coef'], do_GP=do_GP)
        dis_fake_loss = discriminator_fake_loss(discr_fake_pred_list=gen_logits_list, mask_list=self.multi_view_mask_list, configs=self.adv_loss_config)
        loss_dict = {'d_real': dis_real_loss, 'd_fake': dis_fake_loss}
        if do_GP:
            grad_penalty = grad_penalty * self.loss_config["Options"]["D_reg_interval"]
            loss_dict['gp'] = grad_penalty
        loss_D_all = dis_real_loss + dis_fake_loss + grad_penalty

        return loss_D_all, loss_dict



    @staticmethod
    def combine_g_d_loss_dict(loss_dict_g, loss_dict_d):
        # assert on overlap in keys between two dict
        assert len(set(loss_dict_g.keys()).intersection(set(loss_dict_d.keys()))) == 0
        combined_dict = loss_dict_g.copy()
        combined_dict.update(loss_dict_d)
        return combined_dict


    def training_step(self, batch, batch_idx):
        """
        after upgrading to pytorch_lightning >=2.0.0, the optimizer idx is no longer supported
        instead, for GAN training, we have to use the manual optimization method provided by pytorch_lightning
        here is the link for tutorial: https://lightning.ai/docs/pytorch/stable/model/manual_optimization.html
        :param batch: batch["image"]: 3d image with shape (N, C=1, H, W, D); batch["mask"]: 3d mask with shape (N, C=1, H, W, D)
        :param batch_idx: id of batch
        :return:
        """
        # todo: implement the validation sample for visualization in the future
        # if self.global_step % self.sample_period == 0:
        #     self._sample(batch)
        batch = self.add_info_in_batch(batch)
        self.mae.eval()
        g_opt, d_opt = self.optimizers()
        g_sch, d_sch = self.lr_schedulers()
        ######################
        # Optimize Generator #
        ######################
        self.G.requires_grad_(True)
        self.D.requires_grad_(False)
        with torch.no_grad():
            # todo: check this mae function, make sure the "masked_image" is used as input, not the "image"! avoid the data leaking!
            batch = self.mae.forward_batch_return_feature(batch, mae_feature_type=self.mae_config["mae_feature_type"], fake_forward=self.mae_config["debug_without_mae"])
            # the type can be single or multiple, and will be used in the generator according to its needed type
        loss_g, loss_dict_g = self.train_G(batch)

        g_opt.zero_grad()
        self.manual_backward(loss_g)
        g_sch.step()
        ##########################
        # Optimize Discriminator #
        ##########################
        self.G.requires_grad_(False)
        self.D.requires_grad_(True)
        # processing 1 or multiple layers in train_D
        loss_d, loss_dict_d = self.train_D(batch)

        # how did the pl know the loss_d should use d_opt to optimize? not g_opt?
        # my guess: when config the optimizer, the parameter is given, self.manual_backward, only the d can be optimized when calculating the loss_d
        d_opt.zero_grad()
        self.manual_backward(loss_d)
        d_sch.step()

        loss_dict = self.combine_g_d_loss_dict(loss_dict_g, loss_dict_d)
        # todo: combine the loss info to log in G and D
        self.log_dict(add_prefix_to_keys(loss_dict, 'train/'))

    def get_progress_bar_dict(self):
        # don't show the version number and show the lr of g and d
        items = super().get_progress_bar_dict()
        items.pop("v_num", None)
        if hasattr(self, 'g_lr'):
            items['g_lr'] = self.g_lr   # this is obtained in the training_step_end
        if hasattr(self, 'd_lr'):
            items['d_lr'] = self.d_lr
        items['size'] = self.img_size
        return items

    def reset_ema(self):
        self.G_ema = copy.deepcopy(self.G)

    def ema_update(self):
        if self.ema_config['use_ema']:
        #     # Update ema.
            with torch.no_grad():
                for p_ema, p in zip(self.G_ema.parameters(), self.G.parameters()):
                    p_ema.copy_(p.lerp(p_ema, self.ema_config['ema_beta']))
                for b_ema, b in zip(self.G_ema.buffers(), self.G.buffers()):
                    b_ema.copy_(b)
                if self.ema_config['ema_update']:
                    if 'encoder' in self.ema_config['ema_range']:
                        # copy the encoder part of the generator from G_ema to G
                        for p_ema, p in zip(self.G_ema.encoder.parameters(), self.G.encoder.parameters()):
                            p.copy_(p_ema)
                        for b_ema, b in zip(self.G_ema.encoder.buffers(), self.G.encoder.buffers()):
                            b.copy_(b_ema)
                    if 'mlp_decoder' in self.ema_config['ema_range']:
                        # copy the decoder part of the generator from G_ema to G
                        for p_ema, p in zip(self.G_ema.mlp_decoder.parameters(), self.G.mlp_decoder.parameters()):
                            p.copy_(p_ema)
                        for b_ema, b in zip(self.G_ema.mlp_decoder.buffers(), self.G.mlp_decoder.buffers()):
                            b.copy_(b_ema)


    def training_step_end(self, batch_parts_outputs):
        # todo: implement the eam in the future

        self.ema_update()

        full_loss = (batch_parts_outputs['loss'].mean()
                     if torch.is_tensor(batch_parts_outputs['loss'])  # loss is not tensor when no discriminator used
                     else torch.tensor(batch_parts_outputs['loss']).float().requires_grad_(True))
        log_info = {k: v.mean() for k, v in batch_parts_outputs['log_info'].items()}
        self.log_dict(log_info, on_step=True, on_epoch=False)   # log the loss info
        # todo: check if this logging method is compatible with the latest pytorch_lightning!

        # show learning rate
        sche = self.trainer.lr_schedulers
        self.g_lr = sche[0]['scheduler'].get_lr()[0]    # obtain the learning rate for progess bar to show
        self.d_lr = sche[1]['scheduler'].get_lr()[0]

        return full_loss


    def post_process(self, out: torch.Tensor):
        out = out.detach().cpu().numpy()
        # scale the intensity
        a_min, a_max, b_min, b_max = self.config["ValOptions"]["post_process"]
        out = (out - b_min) / (b_max - b_min) * (a_max - a_min) + a_min # this is the reverse operation, using same parameter in data transforms
        out_single_list = [out[i] for i in range(out.shape[0])]
        return out_single_list

    def save_batch(self, result_tuple, name_tuple):
        for result_list, name_list in zip(result_tuple, name_tuple):
            for result, name in zip(result_list, name_list):
                save_path = os.path.join(self.eval_path, name)
                # save each channel
                # single channel img
                if result.shape[0] == 1:
                    nib.save(result, save_path)
                # multi-channel img
                elif result.shape[0] > 1:
                    for i in range(result.shape[0]):
                        sub_save_name = name.replace(".nii.gz", "") + f"_sub_{i}.nii.gz"
                        sub_save_path = os.path.join(self.eval_path, sub_save_name)
                        nib.save(result[i], sub_save_path)


    def cal_metrics(self, batch):

        pass




    def validation_step(self, batch, batch_idx):
        batch = self.add_info_in_batch(batch)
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
            # for saving the generated image, masked image and the original image
            out_processed_list = self.post_process(outs)
            ori_image_processed_list = self.post_process(batch['image'])
            masked_image_processed_list = self.post_process(batch['image'] * (1 - batch['mask']))
            batch_result_tuple = (out_processed_list, ori_image_processed_list, masked_image_processed_list)
            name_list = batch['names']
            batch_name_tuple = (add_suffix_to_name_list(name_list, "_gen"),
                                  add_suffix_to_name_list(name_list, "_ori"),
                                  add_suffix_to_name_list(name_list, "_masked"))
            # todo: calculate the metrics, currently only the l2 distance
            # todo: save folder add the prefix of training step currently
            self.save_batch(batch_result_tuple, batch_name_tuple)


    def on_validation_epoch_end(self):
        # combine the statistics of the validation results

        # make the networks into train mode after validation
        self.G.train()
        self.D.train()
        pass

    def _sample(self, batch):
        pass


    def configure_optimizers(self):
        opt_args = self.config['Optimizer']
        g_optimizer = torch.optim.Adam(self.G.parameters(), lr=opt_args['g_opt']['lr'],
                                       betas=(opt_args['g_opt']['beta1'], opt_args['g_opt']['beta2']), eps=1e-8)
        d_optimizer = torch.optim.Adam(self.D.parameters(), lr=opt_args['d_opt']['lr'],
                                       betas=(opt_args['d_opt']['beta1'], opt_args['d_opt']['beta2']), eps=1e-8)
        # load pre-trained opt params
        if self.g_opt_state is not None:
            g_optimizer.load_state_dict(self.g_opt_state)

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































