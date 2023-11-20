import pytorch_lightning as pl
from torch.utils.data import DataLoader
from .med_datasets import Inpaint3DTrainingDataset, get_non_train_dataset

class Inpaint3DDataModule(pl.LightningDataModule):
    def __init__(self, config):
        super().__init__()
        self.med3d_train = None
        self.med3d_val = None
        self.med3d_test = None
        self.med3d_predict = None
        self.config = config["datamodule"]

    def setup(self, stage: str = None):
        if stage == "fit":
            self.med3d_train = Inpaint3DTrainingDataset(self.config, mode="train")
            self.med3d_val = get_non_train_dataset(self.config, mode="val")
        elif stage == "test":
            self.med3d_test = get_non_train_dataset(self.config, mode="test")
        elif stage == "predict":
            self.med3d_predict = get_non_train_dataset(self.config, mode="predict")
        else:
            raise ValueError(f"Stage {stage} not recognized")

    def train_dataloader(self):
        return DataLoader(self.med3d_train, batch_size=self.config["train"]["batch_size"],
                          num_workers=self.config["train"]["num_workers"], persistent_workers=True)

    def val_dataloader(self):
        return DataLoader(self.med3d_val, batch_size=self.config["val"]["batch_size"],
                          num_workers=self.config["val"]["num_workers"], persistent_workers=True)

    def test_dataloader(self):
        return DataLoader(self.med3d_test, batch_size=self.config["test"]["batch_size"],
                            num_workers=self.config["test"]["num_workers"], persistent_workers=True)

    def predict_dataloader(self):
        return DataLoader(self.med3d_predict, batch_size=self.config["predict"]["batch_size"],
                            num_workers=self.config["predict"]["num_workers"], persistent_workers=True)

    def teardown(self, stage: str):
        # Used to clean-up when the run is finished
        pass
