import os
import csv
import shutil
import json
import pandas as pd
from bioscan_imgfilter.models.train_helper_functions import open_config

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
    with open(metadata_path, 'r') as f:
        data = json.load(f)
        
        # If data is a list of dicts
        if isinstance(data, list):
            for record in data: 
                original_training_imgs.add(record["model_id"])

    return original_training_imgs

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


# remove images that were used to train the classifier or are part of the existing test data
def remove_annotated_ids(
    process_ids: set, annotations_path: str, existing_test_data_json_path: str
):

    # Remove images found in training data annotations file
    with open(annotations_path) as file_obj:
        reader_obj = csv.DictReader(file_obj)
        for row in reader_obj:
            img_name = os.path.splitext(os.path.basename(row["filename"]))[0]
            process_ids.discard(img_name)

    If test data has been previously sampled (test_imgs.json), remove them from current sample
    if os.path.exists(existing_test_data_json_path):
        with open(existing_test_data_json_path, "r") as f:
            json_data = json.load(f)

            # Extract all image IDs from the JSON data and remove them from process_ids
            for item in json_data:
                if "id" in item and isinstance(item["id"], str):
                    process_ids.discard(item["id"])

    return process_ids


def trim_test_data_to_exact_size(process_ids: set, required_sample_size: int = 25211):
    if len(process_ids) > required_sample_size:
        process_ids = set(list(process_ids)[:required_sample_size])
        print(f"Final: {len(process_ids)} images selected")
    return process_ids


# gets images that were not found in training as test images
def get_test_images(process_ids: set, source_dir: str, csv_dest_dir: str, img_dest_dir: str, test_txt_name):

    os.makedirs(csv_dest_dir, exist_ok=True)
    csv_file_pth = os.path.join(csv_dest_dir, test_txt_name)

    with open(csv_file_pth, "w", newline="") as f:
        writer = csv.writer(f)

        copied = 0
        for dirpath, _, filenames in os.walk(source_dir):
            for filename in filenames:
                file_id = os.path.splitext(filename)[0]

                if file_id in process_ids:

                    # write the file name to corresponding text file if file doesnt already exist
                    writer.writerow([file_id])

                    src_path = os.path.join(dirpath, filename)

                    # writer.writerow([src_path]) # write full path if want to go through with inference
                    os.makedirs(img_dest_dir, exist_ok=True)
                    shutil.copy(src_path, img_dest_dir)
                    copied += 1
                # else:
                #     print(file_id)
                    
    print(f"Copied {copied} images")



def main():
    config_path = "config.yaml"
    cfg = open_config(config_path)

    training_annotations = cfg["failed_crop_subset"]["failed_crop_anns"]
    bioscan_5m_imgs = cfg["global_paths"]["bioscan_5m_imgs"]
    bioscan_5m_metadata = cfg["global_paths"]["bioscan_5m_metadata"]
    cropped_bioscan_5m_imgs = cfg["global_paths"]["cropped_bioscan_5m_imgs"]
    test_imgs_uncropped = cfg["test_classes"]["uncropped"]
    test_imgs_cropped = cfg["test_classes"]["cropped"]
    random_sample_25k_file_name = cfg["test_classes"]["random_sample_25k_file"]
    zero_px_imgs_file_name = cfg["test_classes"]["zero_px_imgs_file"]
    existing_test_imgs_json_pth = cfg["test_classes"]["test_imgs_json_pth"]
    csv_dest_dir = cfg["test_classes"]["test_data"]

    # Get a random sample of images
    # Note: pick larger sample size than needed incase image already in train/test and needs to be removed
    # process_ids = random_sample_metadata(
    #     bioscan_5m_metadata, sample_size=50422, seed=42
    # )

    # # remove any images that have been used as training data or have already been selected as test images
    # process_ids = remove_annotated_ids(
    #     process_ids, training_annotations, existing_test_imgs_json_pth
    # )

    # If oversampled, trim set to number of images required
    # process_ids = trim_test_data_to_exact_size(process_ids, required_sample_size=25211)

    # Get all images that are less than or equal to a specified pixel size
    process_ids = load_low_measurement_ids(bioscan_5m_metadata, px_size=0)

    # remove any images that have been used as training data or have already been selected as test images
    process_ids = remove_annotated_ids(process_ids, training_annotations, existing_test_imgs_json_pth)

    # failed_crop_pth = "/localhome/mga113/Documents/Mrinal_2024/BIOSCAN_imgfilter/dataset/metadata/failed_crop_imgs.json"
    # failed_crop_file_name = "failed_crop_imgs.csv"

    # process_ids = img_ids_to_set(failed_crop_pth)

    # gets uncropped test images and specifiy the file name depending on the the type of sample you are collecting
    get_test_images(
        process_ids, bioscan_5m_imgs, csv_dest_dir, test_imgs_uncropped, zero_px_imgs_file_name
    )

    # gets corresponding cropped test images
    get_test_images(
        process_ids,
        cropped_bioscan_5m_imgs,
        csv_dest_dir, 
        test_imgs_cropped,
        zero_px_imgs_file_name,
    )


if __name__ == "__main__":
    main()
