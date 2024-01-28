from .generator import create_generator
from .discriminator import create_discriminator
from MAE3d.lib.models.mae3d import build_mae3d

# create pretrained mae

def create_pretrained_mae(config):
    # create the model and load previous checkpoint
    mae = build_mae3d(config, config["pretrained_path"]) # this config is specially used for MAE3D model
    return mae



def create_networks(config):
    # the all_config["model"] part is passed here as config
    # create a network compositions, each network is a nn.Module, returned as a dict
    pretrained_mae = create_pretrained_mae(config["PretrainedMAE3D"])
    generator = create_generator(config["Generator"])
    discriminator = create_discriminator(config["Discriminator"])
    return dict(mae=pretrained_mae, generator=generator, discriminator=discriminator)