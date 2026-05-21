import pysolr
from pathlib import Path
import h5py
from PIL import Image
from tqdm import tqdm
import io
import numpy as np
import pandas as pd
from types import SimpleNamespace
import requests

IMAGE_PATH = "/datasets/internal/bioscan/bioscan5M/packaging/BIOSCAN_5M/released/bioscan5m/images"

URL = "https://spathi.cmpt.sfu.ca/data/bioscan/bioscan5m/images"

BATCH_SIZE = 500
MAX_IMAGE_BYTES = 35000

def pil_image_to_bytes(img):
    binary_data_io = io.BytesIO()
    img.save(binary_data_io, format="JPG")
    binary_data = binary_data_io.getvalue()
    return np.frombuffer(binary_data, dtype=np.uint8)

def encode_image_to_padded_bytes(image, max_bytes):
    encoded = pil_image_to_bytes(image)
    byte_length = len(encoded)

    if byte_length > max_bytes:
        raise ValueError(
            f"Encoded image exceeds max size: "
            f"{byte_length} > {max_bytes}"
        )

    padded = np.zeros(max_bytes, dtype=np.uint8)

    padded[:byte_length] = encoded

    return padded, byte_length

def get_existing_pids():
    print("Getting exisiting pids in the hdf5...")
    existing_pids = set()

    with h5py.File("dataset/BIOSCAN_5M.hdf5", "r") as f:
        for split in ["train", "val", "test", "unassigned"]:
            pids = f[split]["processid"].asstr()[:]
            existing_pids.update(f[split]["processid"].asstr()[:])

    print("Finished.")

    return existing_pids

# perform solr lookup in batches for efficiency
def get_solr_records(metadata_source="release"):

    print("Getting solr records...")

    solr_base_url = "https://spathi.cmpt.sfu.ca/solr" # os.environ["SOLR_BASE_URL"]
    solr = SimpleNamespace(
        release = pysolr.Solr(solr_base_url + "/bioscan5m/", always_commit=True),
        latest = pysolr.Solr(solr_base_url + "/bioscan5m_latest/", always_commit=True),
    )

    solr_client = getattr(solr, metadata_source)

    start = 0
    rows = 10000

    records = []

    while True:

        results = list(solr_client.search("*:*", fl="processid, split, chunk", start=start, rows=rows))

        if not results:
            break

        records.extend(results)
        start += rows

    print("Solr records retrieved.")
    
    return records

def get_image(pid, split, chunk):
    url = (
        f"{URL}/"
        f"cropped_256/{split}/{chunk}/{pid}.jpg"
    )

    try:
        response = requests.get(url, timeout=30)

        return Image.open(io.BytesIO(response.content)).convert("RGB")
    
    except Exception as e:
        return None

def append_dataset(group, dataset_name, new_data):
    dataset = group[dataset_name]

    current_size = dataset.shape[0]
    new_size = current_size + len(new_data)

    dataset.resize((new_size,) + dataset.shape[1:])

    dataset[current_size:new_size] = new_data

def append_entries(group, entries):
    if len(entries)==0:
        return

    processids = np.array([e["pid"] for e in entries], dtype="S")
    encoded_images = np.array([e["cropped_img"] for e in entries], dtype=np.uint8)
    image_lengths = np.zeros([e["cropped_img_mask"] for e in entries], dtype=np.int32)

    append_dataset(group, "processid", processids)
    append_dataset(group, "cropped_images", encoded_images)
    append_dataset(group, "cropped_images_mask", image_lengths)

    for k in [
        "empty",
        "blurry",
        "frag",
        "valid",
        "larvae",
        "overexposed",
        "multi_insect",
        "bad_colour_balance"
    ]:
        append_dataset(group, k, np.array([e[k] for e in entries], dtype=np.int8))


def main():

    df = pd.read_csv("dataset/data_splits/annotations_with_splits.csv")
    df = df.set_index("id")

    with h5py.File("dataset/BIOSCAN_5M.hdf5", "a") as f:

        existing = get_existing_pids()
        solr = get_solr_records()

        groups = {
            "train": [],
            "val": [],
            "test": [],
            "unassigned": [],
        }

        print("Getting data for each solr record...")
        for item in tqdm(solr):

            pid = item["processid"]

            if pid in existing:
                continue

            solr_split = item["split"]
            chunk = item["chunk"]
            img = get_image(pid, solr_split, chunk)
            
            if img is None:
                continue

            padded, length = encode_image_to_padded_bytes(img, MAX_IMAGE_BYTES)

            if pid in df.index:
                row = df.loc[pid]

                split = row["split"]
                labels = {
                    "empty": row["empty"],
                    "blurry": row["blurry"],
                    "frag": row["frag"],
                    "valid": row["valid"],
                    "larvae": row["larvae"],
                    "overexposed": row["overexposed"],
                    "multi_insect": row["multi_insect"],
                    "bad_colour_balance": row["bad_colour_balance"],
                }
            else:
                split = "unassigned"

                labels = {
                    k: -1 for k in [
                        "empty","blurry","frag","valid","larvae","overexposed","multi_insect","bad_colour_balance"
                    ]
                }

            print("Appending group data...")
            groups[split].append({
                "pid": pid,
                "cropped_img": padded,
                "cropped_img_mask": length,
                **labels
            })

        print("Appending the datasets...")
        for split, data in groups.items():

            if split not in f:
                continue

            append_entries(f[split], data)

if __name__ == "__main__":
    main()
