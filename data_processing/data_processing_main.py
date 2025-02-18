import os
from blur_detection import load_and_process_data
from crop_images import process_image
from fragmentation import process_fragmentation_images


def main():

    INPUT_DIR = os.path.abspath("dataset/failed_crop_subset/")
    OUTPUT_DIR = "dataset/filtered_imgs/invalid_imgs"
    directories = ["cropped_imgs", "empty_imgs"]

    # crop images
    process_image(INPUT_DIR, OUTPUT_DIR, directories)

    MAPPING_DIR = "dataset/filtered_imgs/invalid_imgs/cropped_imgs"
    threshold = 60.0
    directories = ["uncropped_blurry_imgs", "uncropped_clear_imgs"]

    # blur detection
    load_and_process_data(MAPPING_DIR, INPUT_DIR, OUTPUT_DIR, threshold, directories)

    # fragmentation detection
    INPUT_DIR = "dataset/filtered_imgs/invalid_imgs/uncropped_clear_imgs"
    FRAGMENTATION_DIR = "dataset/filtered_imgs/fragmented_imgs"
    VALID_DIR = "dataset/filtered_imgs/valid_imgs"
    directories = ["fragmented_imgs"]  # Make sure this is a list
    margin = 50
    
    process_fragmentation_images(INPUT_DIR, FRAGMENTATION_DIR, VALID_DIR, margin, directories)


if __name__ == "__main__":
    main()
