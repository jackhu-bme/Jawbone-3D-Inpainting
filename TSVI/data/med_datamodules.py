import pytorch_lightning as pl
from torch.utils.data import DataLoader
from .med_datasets import Inpaint3DTrainingDataset, get_non_train_dataset

class Inpaint3DDataModule(pl.LightningDataModule):
    def __init__(self, config, train_sampler=None, embedder=None):
        super().__init__()
        self.med3d_train = None
        self.med3d_val = None
        self.med3d_test = None
        self.med3d_predict = None
        self.config = config
        self.dataset_config = config["dataset"]

        self.train_sampler = train_sampler
        self.embedder = embedder

    def setup(self, stage: str = None):
        if stage == "fit":
            self.med3d_train = Inpaint3DTrainingDataset(self.dataset_config, mode="train", sampler=self.train_sampler, embedder=self.embedder)
            self.med3d_val = get_non_train_dataset(self.dataset_config, mode="val")
        elif stage == "test":
            self.med3d_test = get_non_train_dataset(self.dataset_config, mode="test")
        elif stage == "predict":
            self.med3d_predict = get_non_train_dataset(self.dataset_config, mode="predict")
        else:
            raise ValueError(f"Stage {stage} not recognized")

    def train_dataloader(self):
        train_workers = self.config["train"]["num_workers"]
        persistent = self.config["train"]["num_workers"] > 0
        return DataLoader(self.med3d_train, batch_size=self.config["train"]["batch_size"],
                          num_workers=train_workers, persistent_workers=persistent)

    def val_dataloader(self):
        val_workers = self.config["val"]["num_workers"]
        persistent = self.config["val"]["num_workers"] > 0
        return DataLoader(self.med3d_val, batch_size=self.config["val"]["batch_size"],
                          num_workers=val_workers, persistent_workers=persistent)

    def test_dataloader(self):
        test_workers = self.config["test"]["num_workers"]
        persistent = self.config["test"]["num_workers"] > 0
        return DataLoader(self.med3d_test, batch_size=self.config["test"]["batch_size"],
                            num_workers=test_workers, persistent_workers=persistent)

    def predict_dataloader(self):
        predict_workers = self.config["predict"]["num_workers"]
        persistent = self.config["predict"]["num_workers"] > 0
        return DataLoader(self.med3d_predict, batch_size=self.config["predict"]["batch_size"],
                            num_workers=predict_workers, persistent_workers=persistent)

    def teardown(self, stage: str):
        # Used to clean-up when the run is finished
        pass
