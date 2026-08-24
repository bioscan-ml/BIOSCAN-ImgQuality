import io
import os
from types import SimpleNamespace
import h5py
import numpy as np
import pysolr
from PIL import Image
from tqdm import tqdm

from bioscan_imgquality.models.train_helper_functions import open_config

config_path = "config.yaml"
cfg = open_config(config_path)

SPLITS = cfg["global_paths"]["splits"]
MAX_IMAGE_BYTES = cfg["global_paths"]["max_img_bytes"]
ALL_LABELS = cfg["global_classes"]["classes"]
IMAGE_ROOT = cfg["global_paths"]["bioscan_5m_imgs"]
MASTER_HDF5_PATH = cfg["global_paths"]["hdf5_path"]

"""
Append newly-split samples into the grouped HDF5
"""
def pil_image_to_bytes(img):
    binary_data_io = io.BytesIO()
    img.save(binary_data_io, format='JPEG')
    binary_data = binary_data_io.getvalue()
    curr_image_np = np.frombuffer(binary_data, dtype=np.uint8)
    return curr_image_np

def encode_image_to_padded_bytes(image, max_bytes):
    byte_data = pil_image_to_bytes(image)
    enc_length = byte_data.size

    if enc_length > max_bytes:
        print(f"Encoded image exceeds max size: {enc_length} > {max_bytes}")
        return None

    enc_padded = np.zeros(max_bytes, dtype=np.uint8)
    enc_padded[:enc_length] = byte_data

    return enc_padded, enc_length

def build_pid_lookup(hdf5_file):
    pid_lookup = {}

    for split in SPLITS:
        group = hdf5_file[split]

        pids = group["processid"].asstr()[:]

        for idx, pid in enumerate(pids):

            if pid in pid_lookup:
                raise ValueError(
                    f"Duplicate processid '{pid}' found in HDF5 "
                    f"(already exists in {pid_lookup[pid]['split']}, "
                    f"also found in {split})."
                )

            pid_lookup[pid] = {
                "split": split,
                "index": idx,
            }

    print(f"Indexed {len(pid_lookup):,} images already in HDF5.")

    return pid_lookup

def build_solr_lookup(metadata_source="release"):
    solr_base_url = "https://spathi.cs.sfu.ca/solr"

    solr = SimpleNamespace(
        release=pysolr.Solr(
            solr_base_url + "/bioscan5m/",
            always_commit=True,
        ),
        latest=pysolr.Solr(
            solr_base_url + "/bioscan5m_latest/",
            always_commit=True,
        ),
    )

    solr_client = getattr(solr, metadata_source)

    lookup = {}

    start = 0
    rows = 10000

    while True:

        results = list(
            solr_client.search(
                "*:*",
                fl="processid,split,chunk",
                start=start,
                rows=rows,
            )
        )

        if not results:
            break

        for record in results:

            lookup[record["processid"]] = {
                "split": record["split"],
                "chunk": record.get("chunk"),
            }

        start += rows

    print(f"Indexed {len(lookup):,} Solr records.")

    return lookup

def get_cropped_img(split, chunk, pid):
    if chunk is None:
        img_path = os.path.join(IMAGE_ROOT, "cropped_256", split, f"{pid}.jpg")
    else:
        img_path = os.path.join(IMAGE_ROOT, "cropped_256", split, str(chunk), f"{pid}.jpg")

    try:
        return Image.open(img_path).convert("RGB")
    except Exception:
        return None

def get_original_img(split, chunk, pid):
    if chunk is None:
        img_path = os.path.join(IMAGE_ROOT, "original_256", split, f"{pid}.jpg")
    else:
        img_path = os.path.join(IMAGE_ROOT, "original_256", split, str(chunk), f"{pid}.jpg")

    try:
        return Image.open(img_path).convert("RGB")
    except Exception:
        return None

def append_new_split_samples(hdf5_file, new_split_df, pid_lookup, solr_lookup, all_labels=ALL_LABELS):
    added = 0
    already_present = 0
    missing_solr = 0
    missing_images = 0
    encode_failed = 0

    for _, row in tqdm(new_split_df.iterrows(), total=len(new_split_df)):

        pid = str(row["id"])
        target_split = row["split"]

        if target_split not in SPLITS:
            continue

        if pid in pid_lookup:
            already_present += 1
            continue

        solr_record = solr_lookup.get(pid)
        if solr_record is None:
            missing_solr += 1
            continue

        image_split = solr_record["split"]
        chunk = solr_record.get("chunk")

        original = get_original_img(image_split, chunk, pid)
        cropped = get_cropped_img(image_split, chunk, pid)

        if original is None or cropped is None:
            missing_images += 1
            continue

        group = hdf5_file[target_split]

        original_max_bytes = group["original_images"].shape[1]
        cropped_max_bytes = group["cropped_images"].shape[1]

        original_encoded = encode_image_to_padded_bytes(original, original_max_bytes)
        cropped_encoded = encode_image_to_padded_bytes(cropped, cropped_max_bytes)

        if original_encoded is None or cropped_encoded is None:
            encode_failed += 1
            continue

        original_bytes, original_len = original_encoded
        cropped_bytes, cropped_len = cropped_encoded

        new_idx = len(group["processid"])

        for key in group.keys():
            group[key].resize(new_idx + 1, axis=0)

        group["processid"][new_idx] = np.bytes_(pid)

        group["original_images"][new_idx] = original_bytes
        group["original_images_mask"][new_idx] = original_len

        group["cropped_images"][new_idx] = cropped_bytes
        group["cropped_images_mask"][new_idx] = cropped_len

        for label in all_labels:
            group[label][new_idx] = np.int8(row[label])

        pid_lookup[pid] = {
            "split": target_split,
            "index": new_idx,
        }

        added += 1

    print(f"\nAdded {added:,} new samples to master HDF5.")
    print(f"Already present (skipped): {already_present:,}")
    print(f"Missing Solr metadata: {missing_solr:,}")
    print(f"Missing images: {missing_images:,}")
    print(f"Encoding failures: {encode_failed:,}")

    return {
        "added": added,
        "already_present": already_present,
        "missing_solr": missing_solr,
        "missing_images": missing_images,
        "encode_failed": encode_failed,
    }

def update_hdf5_with_new_split(new_split_df, metadata_source="release"):

    if len(new_split_df) == 0:
        print("No new samples to add to the HDF5.")
        return None

    with h5py.File(MASTER_HDF5_PATH, "a") as f:
        print("Building HDF5 PID lookup...")
        pid_lookup = build_pid_lookup(f)

        print("Building Solr lookup...")
        solr_lookup = build_solr_lookup(metadata_source)

        stats = append_new_split_samples(
            f,
            new_split_df,
            pid_lookup,
            solr_lookup,
            all_labels=ALL_LABELS,
        )

    return stats