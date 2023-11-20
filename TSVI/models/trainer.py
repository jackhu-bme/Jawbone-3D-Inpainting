import pytorch_lightning as pl
from pytorch_lightning.utilities.types import TRAIN_DATALOADERS


class Inpaint3DTrainer(pl.LightningModule):
    def __init__(self, model, config, ckpt_path):
        super().__init__()
        self.model = model
        self.config = config
        self.ckpt_path = ckpt_path


    def train_G(self, batch):
        pass


    def train_D(self, batch):
        pass

































