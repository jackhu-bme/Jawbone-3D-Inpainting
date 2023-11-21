import torch
import torch.nn.functional as F

def interpolate_mask(mask, shape, allow_scale_mask=False, mask_scale_mode='nearest'):
    """

    :param mask:
    :param shape:
    :param allow_scale_mask:
    :param mask_scale_mode:
    :return:
    """
    assert mask is not None
    assert allow_scale_mask or shape == mask.shape[-2:]
    if shape != mask.shape[-2:] and allow_scale_mask:
        if mask_scale_mode == 'maxpool':
            mask = F.adaptive_max_pool2d(mask, shape)
        else:
            mask = F.interpolate(mask, size=shape, mode=mask_scale_mode)
    return mask


def generator_loss(discr_fake_pred_list: list[torch.Tensor], mask_list=None, configs=None):
    """

    :param discr_fake_pred_list:
    :param mask_list:
    :param :
    :return:
    """
    def generator_loss_single(discr_fake_pred: torch.Tensor, dis_f=F.softplus, mask=None, configs=None):
        fake_loss = dis_f(-discr_fake_pred)
        # == if masked region should be treated differently
        if (configs['mask_as_fake_target'] and configs['extra_mask_weight_for_gen'] > 0) or not configs['use_unmasked_for_gen']:
            mask = interpolate_mask(mask, discr_fake_pred.shape[-2:], configs['allow_scale_mask'], configs['mask_scale_mode'])
            if not configs['use_unmasked_for_gen']:
                fake_loss = fake_loss * mask
            else:
                pixel_weights = 1 + mask * configs['extra_mask_weight_for_gen']
                fake_loss = fake_loss * pixel_weights
        return fake_loss.mean() * configs['weight']
    if configs["type"] == "softplus":
        dis_f = F.softplus
    else:
        raise NotImplementedError
    fake_loss_total = 0.
    for discr_fake_pred, mask in zip(discr_fake_pred_list, mask_list):
        fake_loss_single = generator_loss_single(discr_fake_pred, dis_f, mask, configs)
        fake_loss_total += fake_loss_single
    return fake_loss_total



# todo: finish this function, change into list version and add mask, use interpolation
def feature_matching_loss(fake_features_list, target_features_list, mask_list=None):
    def feature_matching_loss_single(fake_features, target_features, mask=None):
        if mask is None:
            res = torch.stack([F.mse_loss(fake_feat, target_feat)
                               for fake_feat, target_feat in zip(fake_features, target_features)]).mean()
        else:
            res = 0
            norm = 0
            for fake_feat, target_feat in zip(fake_features, target_features):
                cur_mask = F.interpolate(mask, size=fake_feat.shape[-2:], mode='bilinear', align_corners=False)
                error_weights = 1 - cur_mask
                cur_val = ((fake_feat - target_feat).pow(2) * error_weights).mean()
                res = res + cur_val
                norm += 1
            res = res / norm
        return res
    loss_total = 0.
    for fake_features, target_features, mask in zip(fake_features_list, target_features_list, mask_list):
        loss_single = feature_matching_loss_single(fake_features, target_features, mask)
        loss_total += loss_single
    return loss_total



def make_r1_gp(discr_real_pred, real_batch):
    if torch.is_grad_enabled():
        grad_real = torch.autograd.grad(outputs=discr_real_pred.sum(), inputs=real_batch, create_graph=True)[0]
        grad_penalty = (grad_real.view(grad_real.shape[0], -1).norm(2, dim=1) ** 2).mean()
    else:
        grad_penalty = 0
    real_batch.requires_grad = False

    return grad_penalty

def discriminator_real_loss(real_batch_list, discr_real_pred_list, gp_coef, do_GP=True):
    def discriminator_real_loss_single(real_batch, discr_real_pred, gp_coef, do_GP=True):
        real_loss = F.softplus(-discr_real_pred).mean()
        if do_GP:
            grad_penalty_single = (make_r1_gp(discr_real_pred, real_batch) * gp_coef).mean()
        else:
            grad_penalty_single = 0
        return real_loss, grad_penalty_single
    loss_total = 0.
    grad_penalty_total = 0.
    for real_batch, discr_real_pred in zip(real_batch_list, discr_real_pred_list):
        real_loss, grad_penalty = discriminator_real_loss_single(real_batch, discr_real_pred, gp_coef, do_GP)
        loss_total += real_loss
        grad_penalty_total += grad_penalty
    return loss_total, grad_penalty_total


# todo: check the meaning of these configs and choose what this repo needs
def discriminator_fake_loss(discr_fake_pred_list: list[torch.Tensor], mask_list=None, configs=None):
    # the configs comes from config part specified for this loss
    # todo: add these configs in the config
    fake_loss = 0.
    dis_f = F.softplus if ["type"] == "softplus" else None
    for discr_fake_pred in discr_fake_pred_list:
        fake_loss += F.softplus(discr_fake_pred).mean() * ['weight'] if dis_f is not None else None # todo: check this function
    return fake_loss





