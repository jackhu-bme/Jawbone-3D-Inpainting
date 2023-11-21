import pytorch_lightning as pl

import torch.nn.functional as F


from ..networks.losses import (generator_loss, feature_matching_loss, discriminator_real_loss,
                               discriminator_fake_loss)
from ..networks.pcp import ResNetPL

def add_prefix_to_keys(dct, prefix):
    return {prefix + k: v for k, v in dct.items()}

class Inpaint3DModel(pl.LightningModule):
    def __init__(self, model_dict, config, ckpt_path):
        super().__init__()

        self.mae = model_dict["mae"]
        self.G = model_dict["generator"]
        self.D = model_dict["discriminator"]
        self.config = config
        self.ckpt_path = ckpt_path
        self.sampled_gen_img_list_for_train = None  # just used as buffer for storing gen image for training
        self.sampler_dict = None # just used as buffer for storing sampler dict for training

        # adv loss
        self.loss_config = self.config['Loss']
        self.adv_loss_config = self.loss_config['adv']

        # pcp loss
        if self.loss_config.get("pcp", {"weight": 0})['weight'] > 0:
            self.loss_pcp = ResNetPL(**self.config['pcp']).to(self.device)
        else:
            self.loss_pcp = None

        self.keys_to_combine_in_tsvi = ['image', 'mask', 'mae_feats', 'image_shape']    # todo: check if more keys need to be combined

    @staticmethod
    def combine_batch_list_on_keys(batch_list, keys):
        """
        combine the batch list to get a new batch, the data on the chosen keys are cat on the batch size dim
        :param batch_list: batch data in a list
        :param keys: chosen keys
        :return: the new batch, seem as a single batch, but the chosen data by keys are cat on the batch size dim
        """
        new_batch = dict()
        for key in keys:
            new_batch[key] = torch.cat([batch[key] for batch in batch_list], dim=0)
        return new_batch

    def run_G(self, items):
        # todo: check the sample progress
        out_list, sampler_dict = self.G.forward(items)
        sampled_image_list = self.G.sampler.sample_by_dict(items['image'], sampler_dict)
        sampled_mask_list = self.G.sampler.sample_by_dict(items['mask'], sampler_dict)
        combined_out_list = []
        for out, sampled_image, sampled_mask in zip(out_list, sampled_image_list, sampled_mask_list):
            combined_out = sampled_image * (1 - sampled_mask) + out * sampled_mask
            combined_out_list.append(combined_out)
        return combined_out_list, out_list, sampled_image_list, sampled_mask_list, sampler_dict

    def train_G(self, items):
        # the batch contained mae feature maps in items["mae_feats"]
        loss_dict = dict()
        loss_G_all = torch.tensor(0.0, device=items['image'].device)
        items = self.combine_batch_list_on_keys(items, self.keys_to_combine_in_tsvi)
        _, sampled_gen_img_list, sampled_image_list, sampled_mask_list, sampler_dict = self.run_G(items)
        # sampled image/mask has shape: (B * slice_dim, C, h_0, w_0) * 3; h0, w0 is the original slice/patch size of the image except for the "slice_dim"
        self.sampled_gen_img_list_for_train = sampled_gen_img_list    # this way of storing gen image is ugly, todo: find a better way
        self.sampler_dict = sampler_dict
        gen_logits_list, gen_feats_list = self.D(sampled_gen_img_list, input_type=sampler_dict["type"])
        # for gen_logits_list, is a 3-element list, contain [axial_logits, coronal_logits, sagittal_logits]
        # for each logits, is a tensor with shape (B * slice_dim, C, h_6, w_6)
        # for gen_feats list, is a 3-element list of list, contain [axial_feats_list, coronal_feats_list, sagittal_feats_list]
        #  for each list, is a list for tensors, shapes: (B * slice_dim, C, h_i, w_i) for i in range (1, 6)
        adv_gen_loss = generator_loss(discr_fake_pred_list=gen_logits_list, mask_list=sampled_mask_list, configs=self.adv_loss_config) # todo: implement this without considering mask
        loss_G_all += adv_gen_loss
        loss_dict['g_fake'] = adv_gen_loss

        # perceptual loss
        if self.loss_pcp is not None:
            pcp_loss = self.loss_pcp(sampled_gen_img_list, items['image'])
            loss_G_all += pcp_loss
            loss_dict['pcp'] = pcp_loss

        # feature matching
        if self.config['feature_matching']['weight'] > 0:
            _, real_feats_list = self.D(sampled_image_list, input_type=sampler_dict["type"])
            fm_loss = feature_matching_loss(gen_feats_list, real_feats_list) * self.config['feature_matching'][
                'weight']   # todo: remove the use of mask in feature matching loss implementation
            loss_G_all += fm_loss
            loss_dict['fm'] = fm_loss

        # L1 loss
        if self.config['l1']['use_l1']:
            l1_loss_total = 0.
            for sampled_gen_img, sampled_image, sampled_mask in zip(sampled_gen_img_list, sampled_image_list,
                                                                    sampled_mask_list):
                per_pixel_l1 = F.l1_loss(sampled_gen_img, sampled_image, reduction='none')
                l1_mask = sampled_mask * self.config['l1']['weight_missing'] + (1 - sampled_mask) * self.config['l1'][
                    'weight_known']
                l1_loss = (per_pixel_l1 * l1_mask).mean()
                l1_loss_total += l1_loss
            loss_G_all += l1_loss_total
            loss_dict['l1'] = l1_loss_total
        return loss_G_all, loss_dict


    def train_D(self, items, do_GP=True):
        items = self.combine_batch_list_on_keys(items, ['image', 'mask'])
        real_img_tmp = items['image'].requires_grad_(do_GP)
        sampled_real_img_tmp_list = self.G.sampler.sample_by_dict(real_img_tmp, self.sampler_dict)
        sampled_mask_list = self.G.sampler.sample_by_dict(items['mask'], self.sampler_dict)
        real_logits_list, _ = self.D.forward(sampled_real_img_tmp_list)
        sampled_gen_img_list = self.sampled_gen_img_list_for_train
        gen_logits_list, _ = self.D.forward([sampled_gen_img.detach() for sampled_gen_img in sampled_gen_img_list])
        dis_real_loss, grad_penalty = discriminator_real_loss(real_batch_list=sampled_real_img_tmp_list,
                                                              discr_real_pred_list=real_logits_list,
                                                              gp_coef=self.adv_loss_config['gp_coef'], do_GP=do_GP)
        dis_fake_loss = discriminator_fake_loss(discr_fake_pred_list=gen_logits_list, mask_list=sampled_mask_list, configs=self.adv_loss_config)
        loss_dict = {'d_real': dis_real_loss, 'd_fake': dis_fake_loss}
        if do_GP:
            grad_penalty = grad_penalty * self.config["Option"]["D_reg_interval"]
            loss_dict['gp'] = grad_penalty
        loss_D_all = dis_real_loss + dis_fake_loss + grad_penalty

        return loss_D_all, loss_dict


    def ema_update(self):
        # update only the down-sampler in the encoder
        # todo: to be implemented
        pass


    def training_step(self, batch, batch_idx, optimizer_idx):
        """

        :param batch: batch["image"]: 3d image with shape (N, C=1, H, W, D); batch["mask"]: 3d mask with shape (N, C=1, H, W, D)
        :param batch_idx: id of batch
        :param optimizer_idx: id of optimizer
        :return:
        """
        # train G if optimizer id is 0, and ema update G
        # train D if optimizer id is 1
        if self.global_step % self.sample_period == 0 and optimizer_idx == 0:
            self._sample(batch)
        if optimizer_idx == 0:  # step for generator
            self.G.requires_grad_(True)
            self.D.requires_grad_(False)
            self.mae.eval()
            with torch.no_grad():
                batch = self.mae.foward_batch_data(batch)   # todo: implement in mae and check if this is correct
            loss, loss_dict = self.train_G(batch)
        elif optimizer_idx == 1:  # step for discriminator
            self.acr.requires_grad_(False)
            self.D.requires_grad_(True)
            # processing 1 or multiple layers in train_D
            loss, loss_dict = self.train_D(batch)
        else:
            raise NotImplementedError
        return dict(loss=loss, log_info=add_prefix_to_keys(loss_dict, 'train/'))

    def on_train_epoch_end(self):
        pass



    def validation_step(self, batch, batch_idx):
        pass


    def validation_epoch_end(self, outputs):
        pass

    def _sample(self, batch):
        pass


    def configure_optimizers(self):
        opt_args = self.args['optimizer']
        g_optimizer = torch.optim.Adam(self.acr.parameters(), lr=opt_args['g_opt']['lr'],
                                       betas=(opt_args['g_opt']['beta1'], opt_args['g_opt']['beta2']), eps=1e-8)
        d_optimizer = torch.optim.Adam(self.D.parameters(), lr=opt_args['d_opt']['lr'],
                                       betas=(opt_args['d_opt']['beta1'], opt_args['d_opt']['beta2']), eps=1e-8)
        # load pre-trained opt params
        if self.g_opt_state is not None:
            g_optimizer.load_state_dict(self.g_opt_state)

        if self.d_opt_state is not None:
            d_optimizer.load_state_dict(self.d_opt_state)

        g_sche = get_lr_milestone_decay_with_warmup(g_optimizer, num_warmup_steps=opt_args['warmup_steps'],
                                                    milestone_steps=opt_args['decay_steps'],
                                                    gamma=opt_args['decay_rate'])
        g_sche = {'scheduler': g_sche, 'interval': 'step'}  # called after each training step
        d_sche = get_lr_milestone_decay_with_warmup(d_optimizer, num_warmup_steps=opt_args['warmup_steps'],
                                                    milestone_steps=opt_args['decay_steps'],
                                                    gamma=opt_args['decay_rate'])
        d_sche = {'scheduler': d_sche, 'interval': 'step'}  # called after each training step
        return [g_optimizer, d_optimizer], [g_sche, d_sche]































