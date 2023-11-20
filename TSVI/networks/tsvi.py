from .generator import TSVIGenerator


# todo: implement this function after debugging mae 3d



# create generator
def create_generator(config):
    if config["type"] == "TSVIGenerator":
        return TSVIGenerator(config)
    else:
        return NotImplementedError



# discriminator
def create_discriminator(config):
    pass


def create_networks(config):
    # the all_config["model"] part is passed here as config
    # create a network compositions, each network is a nn.Module, returned as a dict
    mae = create_pretrained_mae(config["PretrainedMAE3D"])
    generator = create_generator(config["Generator"])
    discriminator = create_discriminator(config["Discriminator"])
    pass