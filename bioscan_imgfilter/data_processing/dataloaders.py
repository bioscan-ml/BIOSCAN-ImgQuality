import torch
from torchvision import datasets, transforms
from torch.utils.data import Dataset
from PIL import Image
import os
import pandas as pd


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
        just_img_name = os.path.basename(row["filename"])
        img_path = os.path.join(self.root_dir, just_img_name)

        # Load and transform image
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)

        # Multi-hot vector of labels
        labels = torch.tensor(row[self.label_columns].values.astype("float32"))

        return image, labels, img_path


class ImageFolderWithPaths(datasets.ImageFolder):
    """Custom dataset that returns image paths along with the images and labels."""

    def __getitem__(self, index):
        image, label = super().__getitem__(index)
        path, _ = self.imgs[index]  # self.imgs[index] is (path, label)
        return image, label, path  # path is now a clean string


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
def get_datasets(train_dir, val_dir):

    train_transforms, val_transforms = get_transforms()

    # Create datasets
    train_data = ImageFolderWithPaths(train_dir, transform=train_transforms)
    val_data = ImageFolderWithPaths(val_dir, transform=val_transforms)

    return train_data, val_data


# Forthe multilabel model which has mutually inclusive classes
def get_multilabel_datasets(train_anns_csv, val_anns_csv, train_dir, val_dir):

    train_transforms, val_transforms = get_transforms()
    train_data = MultiLabelDataset(
        train_anns_csv, train_dir, transform=train_transforms
    )
    val_data = MultiLabelDataset(val_anns_csv, val_dir, transform=val_transforms)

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
