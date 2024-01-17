from .generator import TSVIGenerator
from .discriminator import NLayer3DDiscriminator, FFCNLayer3DDiscriminator
from MAE3d.lib.models.mae3d import build_mae3d

# todo: implement this function after debugging mae 3d


# create pretrained mae

def create_pretrained_mae(config):
    # create the model and load previous checkpoint
    mae = build_mae3d(config, config["pretrained_path"]) # this config is specially used for MAE3D model
    return mae


# create generator
def create_generator(config):
    if config["type"] == "TSVIGenerator":
        return TSVIGenerator(config)
    else:
        return NotImplementedError



# discriminator
def create_discriminator(config):
    if config["type"] == "NLayerDisWith3DSupport":
        return NLayer3DDiscriminator(config)
    elif config["type"] == "FFCNLayerDiscriminator":
        return FFCNLayer3DDiscriminator(config)
    else:
        return NotImplementedError


def create_networks(config):
    # the all_config["model"] part is passed here as config
    # create a network compositions, each network is a nn.Module, returned as a dict
    pretrained_mae = create_pretrained_mae(config["PretrainedMAE3D"])
    generator = create_generator(config["Generator"])
    discriminator = create_discriminator(config["Discriminator"])
    return dict(mae=pretrained_mae, generator=generator, discriminator=discriminator)