"""Match human annotations to images in the selected HDF5 split."""

import numpy as np
import pandas as pd
from torch.utils.data import DataLoader

from bioscan_imgquality.data_processing.dataloaders import HDF5InferenceDataset


def get_clip_loader(hdf5, annotations_path, labels, split, preprocess, batch_size, workers, device):
    split = None if split == "all" else split
    dataset = HDF5InferenceDataset(hdf5, split=split, transform=preprocess)
    annotations = pd.read_csv(annotations_path, dtype={"id": str})
    missing = sorted({"id", *labels}.difference(annotations.columns))
    if missing:
        raise ValueError(f"Missing annotation columns: {', '.join(missing)}")
    annotation_map = annotations.set_index("id")[labels].to_dict()

    # Auditing does not require running CLIP over millions of unannotated
    # images. Restrict the dataset to IDs present in the annotation file.
    annotated_array = annotations["id"].to_numpy(dtype=str)
    candidate_ids = np.asarray(dataset.pids[dataset.valid_indices], dtype=str)
    matches = np.isin(candidate_ids, annotated_array)
    dataset.valid_indices = dataset.valid_indices[matches]
    if not len(dataset):
        raise ValueError("No annotation IDs matched the selected HDF5 split")
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=(device == "cuda"),
    )
    return loader, annotation_map
