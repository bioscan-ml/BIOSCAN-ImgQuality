import torch
from torchvision import datasets, transforms
from torch.utils.data import Dataset
from PIL import Image
import os
import pandas as pd

from bioscan_imgfilter.models.train_helper_functions import open_config

config_path = "config.yaml"
cfg = open_config(config_path)


class MultiLabelDataset(Dataset):
    def __init__(self, csv_file, root_dir, transform=None):
        self.dataframe = pd.read_csv(csv_file)
        self.label_columns = self.dataframe.columns[1:]
        self.root_dir = root_dir
        self.transform = transform

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, idx):
        row = self.dataframe.iloc[idx]
        img_path = os.path.join(self.root_dir, row["filename"])

        # Load and transform image
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)

        # Multi-hot vector of labels
        labels = torch.tensor(row[self.label_columns].values.astype("float32"))

        return image, labels, img_path


class SingleLabelDataset(Dataset):
    def __init__(self, csv_file, root_dir, transform=None):
        self.df = pd.read_csv(csv_file)
        self.root_dir = root_dir
        self.transform = transform
        self.class_to_idx = cfg["global_classes"]["class_label_map"]

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = os.path.join(self.root_dir, row["filename"])
        label = self.class_to_idx[row["label"]]

        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)

        return image, torch.tensor(label), img_path


def get_transforms():
    # Define the transformations
    train_transforms = transforms.Compose(
        [
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(30),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    val_transforms = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    return train_transforms, val_transforms


# For all models that have mutually exclusive classes
def get_single_label_datasets(train_anns_csv, val_anns_csv, filtered_dir):

    train_transforms, val_transforms = get_transforms()

    train_data = SingleLabelDataset(
        train_anns_csv, filtered_dir, transform=train_transforms
    )
    val_data = SingleLabelDataset(val_anns_csv, filtered_dir, transform=val_transforms)

    return train_data, val_data


# Forthe multilabel model which has mutually inclusive classes
def get_multilabel_datasets(train_anns_csv, val_anns_csv, filtered_dir):

    train_transforms, val_transforms = get_transforms()
    train_data = MultiLabelDataset(
        train_anns_csv, filtered_dir, transform=train_transforms
    )
    val_data = MultiLabelDataset(val_anns_csv, filtered_dir, transform=val_transforms)

    return train_data, val_data


def get_data_loaders(train_data, val_data, batch_size):
    # Create data loaders
    train_loader = torch.utils.data.DataLoader(
        train_data, shuffle=True, batch_size=batch_size
    )
    val_loader = torch.utils.data.DataLoader(
        val_data, shuffle=False, batch_size=batch_size
    )

    return train_loader, val_loader
