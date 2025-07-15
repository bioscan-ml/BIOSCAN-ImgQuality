import os
import csv
import shutil
import pandas as pd
from torch import inf
from bioscan_imgfilter.models.train_helper_functions import open_config


def load_low_measurement_ids(metadata_path: str, threshold: int = 100):
    df = pd.read_csv(metadata_path)
    matching_df = df[df["image_measurement_value"] <= threshold]
    return set(matching_df["processid"].tolist())


def random_sample_metadata(
    metadata_path: str, sample_size: int = 10000, seed: int = 42, threshold: int = 100
):
    df = pd.read_csv(metadata_path)
    sampled_df = df.sample(n=sample_size, random_state=seed)
    matching_df = sampled_df[sampled_df["image_measurement_value"] >= threshold]
    return set(matching_df["processid"].tolist())


# remove images that were used to train the classifier
def remove_annotated_ids(process_ids: set, annotations_path: str):
    with open(annotations_path) as file_obj:
        reader_obj = csv.DictReader(file_obj)
        for row in reader_obj:
            img_name = os.path.splitext(os.path.basename(row["filename"]))[0]
            process_ids.discard(img_name)
    return process_ids


def save_ids_to_csv(process_ids: set, output_path: str):
    pd.Series(sorted(process_ids)).to_csv(output_path, index=False, header=False)


def write_to_csv(csv_file, src_path):
    with open(csv_file, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([src_path])

# gets images that were not found in training as test images
def get_test_images(process_ids: set, source_dir: str, dest_dir:str, test_txt_name):
    
    os.makedirs(dest_dir, exist_ok=True)
    csv_file_pth = os.path.join(dest_dir, test_txt_name)

    with open(csv_file_pth, "w", newline="") as f:
        writer = csv.writer(f)

        copied = 0
        for dirpath, _, filenames in os.walk(source_dir):
            for filename in filenames:
                file_id = os.path.splitext(filename)[0]
                if file_id in process_ids:
                    writer.writerow([file_id])
                    src_path = os.path.join(dirpath, filename)

                    # writer.writerow([src_path]) # write full path if want to go through with inference
                    shutil.copy(src_path, dest_dir)
                    copied += 1
    print(f"Copied {copied} images")


def main():
    config_path = "config.yaml"
    cfg = open_config(config_path)
    training_annotations = cfg["global_paths"]["training_annotations"]
    bioscan_5m_imgs = cfg["global_paths"]["bioscan_5m_imgs"]
    bioscan_5m_metadata = cfg["global_paths"]["bioscan_5m_metadata"]
    cropped_bioscan_5m_imgs = cfg["global_paths"]["cropped_bioscan_5m_imgs"]
    verified_test_anns = cfg["global_paths"]["verified_test_anns"]
    test_imgs_uncropped = cfg["test_classes"]["uncropped"]
    test_imgs_cropped = cfg["test_classes"]["cropped"]

    uncropped_test_imgs_txt_name = "uncropped_test_imgs.txt"
    cropped_test_imgs_txt_name = "cropped_test_imgs.txt"

    process_ids = load_low_measurement_ids(bioscan_5m_metadata, threshold=0)
    # process_ids = random_sample_metadata(bioscan_5m_metadata, sample_size = 10000, seed= 42, threshold = 1500)

    # make sure images are not used in training data or already classified
    process_ids = remove_annotated_ids(process_ids, training_annotations)
    # process_ids = remove_annotated_ids(process_ids, verified_test_anns)

    # save_ids_to_csv(process_ids, 'dataset/initial_test_imgs')

    # gets uncropped test images 
    get_test_images(process_ids, bioscan_5m_imgs, test_imgs_uncropped, uncropped_test_imgs_txt_name)

    # gets corresponding cropped test images
    get_test_images(process_ids, cropped_bioscan_5m_imgs, test_imgs_cropped, cropped_test_imgs_txt_name)


if __name__ == "__main__":
    main()
