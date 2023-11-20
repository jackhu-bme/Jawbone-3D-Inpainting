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
        self.gen_img_for_train = None  # just used as buffer for storing gen image for training

        # adv loss
        self.adv_args = self.config['adversarial']

        # loss
        if self.config.get("resnet_pl", {"weight": 0})['weight'] > 0:
            self.loss_resnet_pl = ResNetPL(**self.config['resnet_pl']).to(self.device)
        else:
            self.loss_resnet_pl = None


    def get_sub_volume(self, volume, sample_region_index_dict):
        # to be implemented, supporting different sample methods, better to move this function to the utils.py
        pass

    def run_G(self, items):
        # todo: consider the sample progress, and the image and mask should also be sampled
        out, sampler_region_index_dict = self.G.forward(items)
        # todo: correct this with get_sub_volume function
        combined_out = items['image'] * (1 - items['mask']) + out * items['mask']
        return combined_out, out

    def train_G(self, items):
        # the batch contained mae feature maps in items["mae_feats"]
        loss_dict = dict()
        loss_G_all = torch.tensor(0.0, device=items['image'].device)
        items = self.combine_batch_list_on_keys(items, self.keys_to_combine_in_tsvi)
        _, gen_img = self.run_G(items)
        self.gen_img_for_train = gen_img    # this way of storing gen image is ugly, todo: find a better way
        gen_logits, gen_feats = self.D.forward(gen_img)
        adv_gen_loss = generator_loss(discr_fake_pred=gen_logits, mask=items['mask'], args=self.adv_args)
        loss_G_all += adv_gen_loss
        loss_dict['g_fake'] = adv_gen_loss

        # perceptual loss
        if self.loss_resnet_pl is not None:
            pcp_loss = self.loss_resnet_pl(gen_img, items['image'])
            loss_G_all += pcp_loss
            loss_dict['pcp'] = pcp_loss

        # feature matching
        if self.config['feature_matching']['weight'] > 0:
            _, real_feats = self.D(items['image'])
            fm_loss = feature_matching_loss(gen_feats, real_feats, mask=None) * self.config['feature_matching'][
                'weight']
            loss_G_all += fm_loss
            loss_dict['fm'] = fm_loss

        # L1 loss
        if self.config['l1']['use_l1']:
            per_pixel_l1 = F.l1_loss(gen_img, items['image'], reduction='none')
            l1_mask = items['mask'] * self.config['l1']['weight_missing'] + (1 - items['mask']) * self.config['l1'][
                'weight_known']
            l1_loss = (per_pixel_l1 * l1_mask).mean()
            loss_G_all += l1_loss
            loss_dict['l1'] = l1_loss
        return loss_G_all, loss_dict


    def train_D(self, items, do_GP=True):
        items = self.combine_batch_list_on_keys(items, ['image', 'mask'])
        real_img_tmp = items['image'].requires_grad_(do_GP)
        real_logits, _ = self.D.forward(real_img_tmp)
        # _, gen_img = self.run_G(items)
        gen_img = self.gen_img_for_train
        gen_logits, _ = self.D.forward(gen_img.detach())
        dis_real_loss, grad_penalty = discriminator_real_loss(real_batch=real_img_tmp, discr_real_pred=real_logits,
                                                              gp_coef=self.adv_args['gp_coef'], do_GP=do_GP)
        dis_fake_loss = discriminator_fake_loss(discr_fake_pred=gen_logits, mask=items['mask'], args=self.adv_args)
        loss_dict = {'d_real': dis_real_loss, 'd_fake': dis_fake_loss}
        if do_GP:
            grad_penalty = grad_penalty * self.D_reg_interval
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
































