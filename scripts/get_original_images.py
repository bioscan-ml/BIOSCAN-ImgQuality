import io
import h5py
import numpy as np
import requests
from PIL import Image
from tqdm import tqdm
from types import SimpleNamespace
import pysolr
import os

import services

URL = "https://spathi.cmpt.sfu.ca/data/bioscan/bioscan5m/images"
IMAGE_ROOT = "/datasets/internal/bioscan/bioscan5M/packaging/BIOSCAN_5M/released/bioscan5m/images"
HDF5_PATH = "/project/3dlg-hcvc/bioscan_img_quality/www/BIOSCAN_5M.hdf5"

# Manually calculated max length of the image size using a sample subset of the dataset
MAX_IMAGE_BYTES = 24273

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

# solr retrieval
# def get_original_img(split, chunk, pid):
#     url = f"{URL}/original_256/{split}/{chunk}/{pid}.jpg"
#     print(url)
#     try:
#         response = session.get(url, timeout=30)
#         response.raise_for_status()
#         print(response.statuse_code, url)
        
#         return Image.open(io.BytesIO(response.content)).convert("RGB")

#     except Exception as e:
#         return None

def get_original_img(split, chunk, pid):

    img_path = os.path.join(
        IMAGE_ROOT,
        "original_256",
        split,
        str(chunk),
        f"{pid}.jpg"
    )

    try:
        return Image.open(img_path).convert("RGB")

    except Exception as e:
        print(f"Failed loading {img_path}: {e}")
        return None

def append_entry(dataset, new_data):
    current_size = dataset.shape[0]

    dataset.resize(current_size + 1, axis=0)

    dataset[current_size] = new_data

# perform solr lookup in batches for efficiency
def get_solr_records(metadata_source="latest"):

    print("Getting solr records...")

    solr_base_url = "https://spathi.cmpt.sfu.ca/solr" # os.environ["SOLR_BASE_URL"]
    solr_base_temp_url = "https://aspis.cmpt.sfu.ca/scene-toolkit-fp/solr"
    
    solr = SimpleNamespace(
        release = pysolr.Solr(solr_base_url + "/bioscan5m/", always_commit=True),
        latest = pysolr.Solr(solr_base_url + "/bioscan5m_latest/", always_commit=True),
    )

    solr_client = getattr(solr, metadata_source)

    start = 0
    rows = 10000

    # lookup = {}
    records = []

    while True:

        results = list(solr_client.search("*:*", fl="processid, split, chunk", start=start, rows=rows))

        if not results:
            break

        records.extend(results)
        start += rows

    print("Solr records retrieved.")
    
    return records


def main(curr_split):

    # if curr_split == "unassigned":

    with h5py.File(HDF5_PATH, "a") as f:

        if "original_images" in f:
            del f["original_images"]
            del f["original_images_mask"]

        print(f"Processing split {curr_split}")

        group = f[curr_split]
        pids = group["processid"].asstr()[:]
        pid_to_index = {pid: idx for idx, pid in enumerate(pids)}

        solr = get_solr_records()

        if "original_images" not in group:
            group.create_dataset(
                "original_images",
                shape=(len(pids), MAX_IMAGE_BYTES),
                dtype=np.uint8,
                chunks=True,
                #compression="gzip",
                maxshape=(None, MAX_IMAGE_BYTES),
            )

            group.create_dataset(
                "original_images_mask",
                shape=(len(pids),),
                dtype=np.int32,
                chunks=True,
                #compression="gzip",
                maxshape=(None,),
            )

        missing_chunks = 0
        found = 0

        print("Getting data for each solr record...")
        for item in tqdm(solr):
            
            pid = item["processid"]
            solr_split = item["split"]
            chunk = item.get("chunk")

            if pid not in pid_to_index:
                continue
            
            if not chunk:
                missing_chunks += 1 
                continue

            img = get_original_img(solr_split, chunk, pid)
            if img is None:
                continue

            padded, length = encode_image_to_padded_bytes(img, MAX_IMAGE_BYTES)

            row_idx = pid_to_index[pid]
            group["original_images"][row_idx] = padded
            group["original_images_mask"][row_idx] = length

            found += 1

        print(f"missing_chunks: {missing_chunks}")
        print(f"found: {found}") 
    
    print("Complete.")
    
if __name__ == "__main__":
    # append in splits - train, val, test, unassigned
    main("val")