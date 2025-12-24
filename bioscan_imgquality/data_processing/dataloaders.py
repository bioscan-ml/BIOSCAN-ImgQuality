import os
import pickle
import torch
from torchvision import transforms
from torch.utils.data import Dataset
from PIL import Image
import pandas as pd

from bioscan_imgquality.models.train_helper_functions import open_config

config_path = "config.yaml"
cfg = open_config(config_path)


class MultiLabelDataset(Dataset):
    def __init__(self, csv_file, root_dir, transform=None):
        self.dataframe = pd.read_csv(csv_file)

        config_path = "config.yaml"
        cfg = open_config(config_path)
        self.label_columns = [c for c in self.dataframe.columns if c in cfg["global_classes"]["classes"]]
        
        self.uncropped_root = cfg["global_paths"]["bioscan_5m_imgs"]
        self.cropped_root = cfg["global_paths"]["cropped_bioscan_5m_imgs"]
        self.transform = transform
        
        # BUILD PATH CACHE ONCE AT INIT (takes a few minutes, but only once)
        # print("Building path cache for uncropped images...")
        self.uncropped_cache = self._build_cache(self.uncropped_root)

        # print("Building path cache for cropped images...")
        self.cropped_cache = self._build_cache(self.cropped_root)
        
        print(f"Cached {len(self.uncropped_cache)} uncropped and {len(self.cropped_cache)} cropped paths")


    def _build_cache(self, root):
        """Build dictionary: img_id -> full_path"""

        cache_path = os.path.join(root, "path_cache.pkl")
        # Load cache if it exists
        if os.path.exists(cache_path):
            with open(cache_path, "rb") as f:
                cache = pickle.load(f)
            return cache
        else:
            cache = {}
            for dirpath, _, files in os.walk(root):
                for f in files:
                    img_id = os.path.splitext(f)[0]
                    cache[img_id] = os.path.join(dirpath, f)

            # Save cache for next time
            with open(cache_path, "wb") as f:
                pickle.dump(cache, f)

            print(f"Saved cache to {cache_path}")
            return cache

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, idx):
        row = self.dataframe.iloc[idx]
        img_id = str(row["id"])

        # ✅ INSTANT LOOKUP (no os.walk!)
        uncropped_path = self.uncropped_cache.get(img_id)
        cropped_path = self.cropped_cache.get(img_id)

        if uncropped_path is None or cropped_path is None:
            raise FileNotFoundError(f"Could not find both images for ID: {img_id}")

        uncropped_img = Image.open(uncropped_path).convert("RGB")
        cropped_img = Image.open(cropped_path).convert("RGB")

        if self.transform:
            uncropped_img = self.transform(uncropped_img)
            cropped_img = self.transform(cropped_img)

        labels = torch.tensor(row[self.label_columns].values.astype("float32"))

        return uncropped_img, cropped_img, labels, img_id
    
class SingleLabelDataset(Dataset):
    def __init__(self, csv_file, root_dir, transform=None):
        self.dataframe = pd.read_csv(csv_file)
        self.transform = transform
        self.class_to_idx = None

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, idx):
        row = self.dataframe.iloc[idx]
        img_path = row["filename"]
        label = int(row["label"])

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


# For the multilabel model which has mutually inclusive classes
def get_multilabel_datasets(train_anns_csv, val_anns_csv, uncropped_dir, cropped_dir):
    train_transforms, val_transforms = get_transforms()

    train_data = MultiLabelDataset(
        csv_file=train_anns_csv,
        root_dir = None,
        transform=train_transforms,
    )

    val_data = MultiLabelDataset(
        csv_file=val_anns_csv,
        root_dir = None,
        transform=val_transforms,
    )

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
