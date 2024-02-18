import torch
import torch.nn.functional as F

def interpolate_mask(mask, shape, allow_scale_mask=False, mask_scale_mode='nearest', as_patch=False):
    """

    :param mask:
    :param shape:
    :param allow_scale_mask:
    :param mask_scale_mode:
    :return:
    """
    assert mask is not None
    if not as_patch:
        assert allow_scale_mask or shape == mask.shape[-2:]
        if shape != mask.shape[-2:] and allow_scale_mask:
            if mask_scale_mode == 'maxpool':
                mask = F.adaptive_max_pool2d(mask, shape)
            else:
                mask = F.interpolate(mask, size=shape, mode=mask_scale_mode)
    else:
        assert allow_scale_mask or shape == mask.shape[-3:]
        if shape != mask.shape[-3:] and allow_scale_mask:
            if mask_scale_mode == 'maxpool':
                mask = F.adaptive_max_pool3d(mask, shape)
            else:
                if mask_scale_mode == 'bilinear':
                    mask_scale_mode = 'trilinear'
                mask = F.interpolate(mask, size=shape, mode=mask_scale_mode)
    return mask


def generator_loss(discr_fake_pred_list: list[torch.Tensor], mask_list=None, configs=None, as_patch=False):
    """

    :param discr_fake_pred_list:
    :param mask_list:
    :param :
    :return:
    """
    def generator_loss_single(discr_fake_pred: torch.Tensor, dis_f_gen=lambda x: F.softplus(-x), mask=None, configs=None, as_patch=False):
        fake_loss = dis_f_gen(discr_fake_pred)
        # == if masked region should be treated differently
        if (configs['mask_as_fake_target'] and configs['extra_mask_weight_for_gen'] > 0) or not configs['use_unmasked_for_gen']:
            mask = interpolate_mask(mask, discr_fake_pred.shape[-2:], configs['allow_scale_mask'], configs['mask_scale_mode'], as_patch=as_patch)
            if not configs['use_unmasked_for_gen']:
                fake_loss = fake_loss * mask
            else:
                pixel_weights = 1 + mask * configs['extra_mask_weight_for_gen']
                fake_loss = fake_loss * pixel_weights
        return fake_loss.mean() * configs['weight']
    if configs["type"] == "softplus":
        dis_f_gen = lambda x: F.softplus(-x)
    elif configs["type"] == "lsgan":
        def ls_gen(logits):
            criterion = torch.nn.MSELoss(reduction='none')
            return criterion(logits, torch.ones_like(logits))
        dis_f_gen = ls_gen
    else:
        raise NotImplementedError
    fake_loss_total = 0.
    for discr_fake_pred, mask in zip(discr_fake_pred_list, mask_list):
        fake_loss_single = generator_loss_single(discr_fake_pred, dis_f_gen, mask, configs, as_patch=as_patch)
        fake_loss_total += fake_loss_single
    return fake_loss_total



# todo: finish this function, change into list version and add mask, use interpolation
def feature_matching_loss(fake_features_list, target_features_list, mask_list=None, configs=None, as_patch=False):
    def feature_matching_loss_single(fake_features, target_features, mask=None, as_patch=False):
        if mask is None:
            res = torch.stack([F.mse_loss(fake_feat, target_feat)
                               for fake_feat, target_feat in zip(fake_features, target_features)]).mean()
        else:
            res = 0
            norm = 0
            for fake_feat, target_feat in zip(fake_features, target_features):
                if as_patch:
                    cur_mask = F.interpolate(mask, size=fake_feat.shape[-3:], mode='trilinear', align_corners=False)
                else:
                    cur_mask = F.interpolate(mask, size=fake_feat.shape[-2:], mode='bilinear', align_corners=False)
                error_weights = 1 - cur_mask
                cur_val = ((fake_feat - target_feat).pow(2) * error_weights).mean()
                res = res + cur_val
                norm += 1
            res = res / norm
        return res
    loss_total = 0.
    if mask_list is not None:
        for fake_features, target_features, mask in zip(fake_features_list, target_features_list, mask_list):
            loss_single = feature_matching_loss_single(fake_features, target_features, mask, as_patch=as_patch)
            loss_total += loss_single
    else:
        for fake_features, target_features in zip(fake_features_list, target_features_list):
            loss_single = feature_matching_loss_single(fake_features, target_features, as_patch=as_patch)
            loss_total += loss_single
    loss_total *= configs['weight']
    return loss_total



def make_r1_gp(discr_real_pred, real_batch):
    if torch.is_grad_enabled():
        grad_real = torch.autograd.grad(outputs=discr_real_pred.sum(), inputs=real_batch, create_graph=True, retain_graph=True)[0]
        grad_penalty = (grad_real.reshape(grad_real.shape[0], -1).norm(2, dim=1) ** 2).mean()
    else:
        grad_penalty = 0
    real_batch.requires_grad = False

    return grad_penalty

def discriminator_real_loss(real_batch_list, discr_real_pred_list, gp_coef, do_GP=True, configs=None):
    def discriminator_real_loss_single(real_batch, discr_real_pred, gp_coef, do_GP=True, dis_f_real=lambda x: F.softplus(-x)):
        real_loss = dis_f_real(discr_real_pred).mean()
        if do_GP:
            grad_penalty_single = (make_r1_gp(discr_real_pred, real_batch) * gp_coef).mean()
        else:
            grad_penalty_single = 0
        return real_loss, grad_penalty_single
    if configs["type"] == "softplus":
        dis_f_real = lambda x: F.softplus(-x)
    elif configs["type"] == "lsgan":
        def ls_dis_real(logits):
            criterion = torch.nn.MSELoss(reduction='none')
            return criterion(logits, torch.ones_like(logits))
        dis_f_real = ls_dis_real
    else:
        raise NotImplementedError("the type of discriminator real loss is not supported")
    loss_total = 0.
    grad_penalty_total = 0.
    for real_batch, discr_real_pred in zip(real_batch_list, discr_real_pred_list):
        real_loss, grad_penalty = discriminator_real_loss_single(real_batch, discr_real_pred, gp_coef, do_GP, dis_f_real)
        loss_total += real_loss * configs['weight']
        grad_penalty_total += grad_penalty * configs['weight']  # the total weight for gp: gp_coef * weight actually!
    return loss_total, grad_penalty_total


# todo: check the meaning of these configs and choose what this repo needs
def discriminator_fake_loss(discr_fake_pred_list: list[torch.Tensor], mask_list=None, configs=None):
    # the configs comes from config part specified for this loss
    # todo: add these configs in the config
    fake_loss_total = 0.
    if configs["type"] == "softplus":
        dis_f_fake = F.softplus
        dis_f_real = lambda x: F.softplus(-x)
    elif configs["type"] == "lsgan":
        def ls_dis_fake(logits):
            criterion = torch.nn.MSELoss(reduction='none')
            return criterion(logits, torch.zeros_like(logits))
        def ls_dis_real(logits):
            criterion = torch.nn.MSELoss(reduction='none')
            return criterion(logits, torch.ones_like(logits))
        dis_f_fake = ls_dis_fake
        dis_f_real = ls_dis_real
    else:
        raise NotImplementedError("the type of discriminator fake loss is not supported")
    for discr_fake_pred, mask in zip(discr_fake_pred_list, mask_list):
        fake_loss = dis_f_fake(discr_fake_pred)
        if not configs['use_unmasked_for_discr'] or configs['mask_as_fake_target']:
            # == if masked region should be treated differently
            mask = interpolate_mask(mask, discr_fake_pred.shape[-2:], configs['allow_scale_mask'], configs['mask_scale_mode'])
            # use_unmasked_for_discr=False only makes sense for fakes;
            # for reals there is no difference between two regions
            fake_loss = fake_loss * mask
            if configs['mask_as_fake_target']:
                fake_loss = fake_loss + (1 - mask) * dis_f_real(discr_fake_pred)
        fake_loss_total += fake_loss.mean() * configs['weight']
    return fake_loss_total





