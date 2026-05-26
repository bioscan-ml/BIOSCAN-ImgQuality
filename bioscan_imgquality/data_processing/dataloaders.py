import os
import pickle
import h5py
import torch
from torchvision import transforms
from torch.utils.data import Dataset
from PIL import Image
import numpy as np
import pandas as pd
import io

from bioscan_imgquality.models.train_helper_functions import open_config

config_path = "config.yaml"
cfg = open_config(config_path)

class HDF5MultiLabelDataset(Dataset):
    """Load multilabel data directly from HDF5 file."""
    
    def __init__(self, csv_file, hdf5_path, split, transform=None):
        """
        Args:
            csv_file: Path to CSV with annotations
            hdf5_path: Path to HDF5 file containing images
            split: Dataset split ('train', 'val', 'test', 'unassigned')
            transform: Optional image transformations
        """
        self.csv_file = csv_file
        self.hdf5_path = hdf5_path
        self.split = split
        self.transform = transform
        
        # Load annotation CSV
        self.dataframe = pd.read_csv(csv_file)
        
        # Get label columns from config
        config_path = "config.yaml"
        cfg = open_config(config_path)
        self.label_columns = [c for c in self.dataframe.columns if c in cfg["global_classes"]["classes"]]
        
        # Create mapping from processid to index in HDF5
        with h5py.File(self.hdf5_path, "r") as f:
            self.hdf5_pids = f[self.split]["processid"].asstr()[:]
        
        # Map CSV ids to HDF5 indices
        self.id_to_hdf5_idx = {pid: idx for idx, pid in enumerate(self.hdf5_pids)}
        
        # Filter dataframe to only include samples in HDF5
        self.dataframe = self.dataframe[self.dataframe["id"].astype(str).isin(self.id_to_hdf5_idx.keys())]
        valid_pids = []

        with h5py.File(self.hdf5_path, "r") as f:
            masks = f[self.split]["original_images_mask"][:]

        for pid in self.dataframe["id"].astype(str):
            idx = self.id_to_hdf5_idx[pid]

            if masks[idx] > 0:
                valid_pids.append(pid)

        self.dataframe = self.dataframe[
            self.dataframe["id"].astype(str).isin(valid_pids)
        ].reset_index(drop=True)

        # self.dataframe = self.dataframe.reset_index(drop=True)
        
        print(f"Loaded {len(self.dataframe)} samples from HDF5 split '{split}'")
    
    def __len__(self):
        return len(self.dataframe)
    
    def __getitem__(self, idx):
        row = self.dataframe.iloc[idx]
        pid = str(row["id"])
        
        # Get index in HDF5 file
        hdf5_idx = int(self.id_to_hdf5_idx[pid])
        
        # Load images from HDF5
        with h5py.File(self.hdf5_path, "r") as f:
            
            split_group = f[self.split]
            
            # Read the encoded images
            original_enc_padded = split_group["original_images"][hdf5_idx].astype(np.uint8)
            original_enc_length = split_group["original_images_mask"][hdf5_idx]
            cropped_enc_padded = split_group["cropped_images"][hdf5_idx].astype(np.uint8) 
            cropped_enc_length = split_group["cropped_images_mask"][hdf5_idx]

        original_enc = original_enc_padded[:original_enc_length] 
        cropped_enc = cropped_enc_padded[:cropped_enc_length] 

        # print("length:", original_enc_length)
        # print("start:", original_enc[:10])
        # print("end:", original_enc[-10:])
        # print("all zero:", np.all(original_enc == 0))

        original_img = Image.open(io.BytesIO(original_enc))
        cropped_img = Image.open(io.BytesIO(cropped_enc))
        
        # Apply transforms
        if self.transform:
            original_img = self.transform(original_img)
            cropped_img = self.transform(cropped_img)
        
        # Get labels
        labels = torch.tensor(row[self.label_columns].values.astype("float32"))
        
        return original_img, cropped_img, labels, pid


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

        # INSTANT LOOKUP (no os.walk!)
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
def get_multilabel_datasets(train_anns_csv, val_anns_csv, uncropped_dir=None, cropped_dir=None, hdf5_path=None):
    """
    Get multilabel datasets from either HDF5 or filesystem.
    
    Args:
        train_anns_csv: Path to training annotations CSV
        val_anns_csv: Path to validation annotations CSV
        uncropped_dir: Path to uncropped images directory (for filesystem mode)
        cropped_dir: Path to cropped images directory (for filesystem mode)
        hdf5_path: Path to HDF5 file (for HDF5 mode)
    
    Returns:
        Tuple of (train_data, val_data) datasets
    """
    train_transforms, val_transforms = get_transforms()

    if hdf5_path is not None:
        # Use HDF5-based loading
        train_data = HDF5MultiLabelDataset(
            csv_file=train_anns_csv,
            hdf5_path=hdf5_path,
            split="train",
            transform=train_transforms,
        )

        val_data = HDF5MultiLabelDataset(
            csv_file=val_anns_csv,
            hdf5_path=hdf5_path,
            split="val",
            transform=val_transforms,
        )
    else:
        # Use filesystem-based loading (original method) --- may get blocked by disk space issues
        train_data = MultiLabelDataset(
            csv_file=train_anns_csv,
            root_dir=None,
            transform=train_transforms,
        )

        val_data = MultiLabelDataset(
            csv_file=val_anns_csv,
            root_dir=None,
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
