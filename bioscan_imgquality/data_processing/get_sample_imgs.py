import os
import csv
import shutil
import json
import pandas as pd
import requests
from bioscan_imgquality.models.train_helper_functions import open_config

"""
This script extracts test images from BIOSCAN-5M based on user-defined criteria.  

Features:
- Allows selection of either:
  - a random subset of images, or  
  - all images within a specified pixel size range. 

- Ensures that chosen test images do not overlap with:
  - training images, or  
  - any images previously selected.  
  
- Produces the following outputs:
  - A directory of cropped images.  
  - A directory of uncropped images.  
  - A text file listing the image IDs used.  
"""


def img_ids_to_set(metadata_path: str):

    original_training_imgs = set()
    with open(metadata_path, "r") as f:
        data = json.load(f)

        # If data is a list of dicts
        if isinstance(data, list):
            for record in data:
                original_training_imgs.add(record["model_id"])

    return original_training_imgs


# Get top "num results" similar images
def get_similar_imgs(img_name_arr: list, num_results: int == 25):

    url = "https://spathi.cmpt.sfu.ca/bioscan-browser/search-id"

    similar_imgs_set = set()

    for img_name in img_name_arr:

        payload = {
            "index_type": "PQ64x4fsr",
            "key_type": "Image",
            "num_results": num_results,
            "process_id": img_name,
            "query_type": "Image",
        }
        headers = {"Content-Type": "application/json"}

        response = requests.post(url, json=payload, headers=headers)
        if response.headers.get("Content-Type", "").startswith("application/json"):
            matches = response.json().get("matches", [])
            for process_id in matches:
                similar_imgs_set.add(process_id)
        else:
            print(f"Error for {img_name}: {response.text}")

    return similar_imgs_set


# Get images that are within a defined pixel size
def load_low_measurement_ids(metadata_path: str, px_size: int = 100):
    df = pd.read_csv(metadata_path)
    matching_df = df[df["image_measurement_value"] <= px_size]
    return set(matching_df["processid"].tolist())


# Get a random sample of images
def random_sample_metadata(
    metadata_path: str, sample_size: int = 10000, seed: int = 42
):
    df = pd.read_csv(metadata_path)
    sampled_df = df.sample(n=sample_size, random_state=seed)
    return set(sampled_df["processid"].tolist())


# remove images that were used to train the classifier or are part of the existing sample data
def remove_existing_ids(
    process_ids: set,
    annotations_path: str,
    existing_sample_data_json_path: str,
    cropped_imgs_dir: str,
):

    # Remove images found in training data annotations file
    with open(annotations_path) as file_obj:
        reader_obj = csv.DictReader(file_obj)
        for row in reader_obj:
            img_name = os.path.splitext(os.path.basename(row["filename"]))[0]
            process_ids.discard(img_name)

    # If test data has been previously sampled (sample_imgs.json), remove them from current sample
    # if os.path.exists(existing_sample_data_json_path):
    #     with open(existing_sample_data_json_path, "r") as f:
    #         json_data = json.load(f)

    #         # Extract all image IDs from the JSON data and remove them from process_ids
    #         for item in json_data:
    #             if "id" in item and isinstance(item["id"], str):
    #                 process_ids.discard(item["id"])

    # Remove if has already been chosen and is in the sample_imgs directory
    if os.path.isdir(cropped_imgs_dir):
        for img in os.listdir(cropped_imgs_dir):
            img_name = os.path.basename(img).split(".")[0]
            if img_name in process_ids:
                process_ids.discard(img_name)

    return process_ids


def trim_sample_data_to_exact_size(process_ids: set, required_sample_size: int = 25211):
    if len(process_ids) > required_sample_size:
        process_ids = set(list(process_ids)[:required_sample_size])
        print(f"Final: {len(process_ids)} images selected")
    return process_ids


# gets images that were not found in training as test images
def get_sample_images(
    process_ids: set,
    source_dir: str,
    csv_dest_dir: str,
    img_dest_dir: str,
    test_txt_name,
):

    os.makedirs(csv_dest_dir, exist_ok=True)
    csv_file_pth = os.path.join(csv_dest_dir, test_txt_name)

    with open(csv_file_pth, "w", newline="") as f:
        writer = csv.writer(f)

        copied = 0
        writer = csv.writer(f)
        writer.writerow(["full_img_pth"]) # header
        
        for dirpath, _, filenames in os.walk(source_dir):
            for filename in filenames:
                file_id = os.path.splitext(filename)[0]

                if file_id in process_ids:

                    full_path = os.path.join(dirpath, filename)

                    # write the file name to corresponding text file if file doesnt already exist
                    writer.writerow([full_path])

                    # src_path = os.path.join(dirpath, filename)

                    # os.makedirs(img_dest_dir, exist_ok=True)
                    # shutil.copy(src_path, img_dest_dir)
                    # copied += 1

    print(f"Copied {copied} images")


def main():
    config_path = "config.yaml"
    cfg = open_config(config_path)

    training_annotations = cfg["failed_crop_subset"]["failed_crop_anns"]
    bioscan_5m_imgs = cfg["global_paths"]["bioscan_5m_imgs"]
    bioscan_5m_metadata = cfg["global_paths"]["bioscan_5m_metadata"]
    cropped_bioscan_5m_imgs = cfg["global_paths"]["cropped_bioscan_5m_imgs"]
    sample_imgs_uncropped = cfg["sample_classes"]["uncropped"]
    sample_imgs_cropped = cfg["sample_classes"]["cropped"]

    random_sample_25k_file_name = cfg["sample_classes"]["random_sample_25k_file"]
    zero_px_imgs_file_name = cfg["sample_classes"]["zero_px_imgs_file"]
    failed_crop_file_name = cfg["sample_classes"]["failed_crop_imgs_file"]
    git_reported_file_name = cfg["sample_classes"]["git_reported_imgs_file"]
    verified_sample_file = cfg["sample_classes"]["verified_sample_file"]

    git_reported_imgs_arr = cfg["sample_classes"]["git_reported_imgs_arr"]
    existing_sample_imgs_json_pth = cfg["sample_classes"]["sample_imgs_json_pth"]
    csv_dest_dir = cfg["sample_classes"]["sample_data"]
    failed_crop_pth = cfg["failed_crop_subset"]["failed_crop_json"]
    verified_imgs_pth = cfg["verified_imgs"]["json_path"]
    ### Get a random sample of images ###
    # Note: pick larger sample size than needed incase image already in train/test and needs to be removed
    # process_ids = random_sample_metadata(
    #     bioscan_5m_metadata, sample_size=50422, seed=42
    # )

    # # remove any images that have been used as training data or have already been selected as test images
    # process_ids = remove_existing_ids(
    #     process_ids,
    #     training_annotations,
    #     existing_sample_imgs_json_pth,
    #     sample_imgs_cropped,
    # )

    # # If oversampled, trim set to number of images required
    # process_ids = trim_sample_data_to_exact_size(
    #     process_ids, required_sample_size=25211
    # )

    ### Get all images that are less than or equal to a specified pixel size ###
    # process_ids = load_low_measurement_ids(bioscan_5m_metadata, px_size=0)

    ## remove any images that have been used as training data or have already been selected as test images
    # process_ids = remove_existing_ids(
    #     process_ids, training_annotations, existing_sample_imgs_json_pth, sample_imgs_cropped
    # )

    ### To get git reported images ###
    # process_ids = get_similar_imgs(git_reported_imgs_arr, num_results = 25)

    # process_ids = remove_existing_ids(
    #     process_ids, training_annotations, existing_sample_imgs_json_pth, sample_imgs_cropped
    # )

    ### To get failed crop images ###
    process_ids = img_ids_to_set(verified_imgs_pth)


    # gets uncropped sample images and specifiy the file name depending on the the type of sample you are collecting
    get_sample_images(
        process_ids,
        bioscan_5m_imgs,
        csv_dest_dir,
        sample_imgs_uncropped,
        # git_reported_file_name,
        # random_sample_25k_file_name
        # zero_px_imgs_file_name
        #failed_crop_file_name
        verified_sample_file
    )

    # gets corresponding cropped test images
    # get_sample_images(
    #     process_ids,
    #     cropped_bioscan_5m_imgs,
    #     csv_dest_dir,
    #     sample_imgs_cropped,
    #     # git_reported_file_name,
    #     # random_sample_25k_file_name
    #     # zero_px_imgs_file_name
    #     failed_crop_file_name
    # )


if __name__ == "__main__":
    main()
