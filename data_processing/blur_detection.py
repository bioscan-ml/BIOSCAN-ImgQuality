import os
import shutil
import cv2
import sys

sys.path.insert(
    0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "utils"))
)
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from utils.helper_functions import (
    load_annotations,
    save_annotations,
    delete_directory,
    create_output_directories,
)


def variance_of_laplacian(image):
    """
    Computes the Laplacian variance of an image to measure its blurriness.
    """
    return cv2.Laplacian(image, cv2.CV_64F).var()


def classify_and_move_image(
    cropped_path,
    original_path,
    image_mapping,
    annotations,
    threshold,
    uncropped_blurry_images_dir,
    uncropped_clear_images_dir,
    original_clear_annotations,
):
    """
    Classifies a cropped image as blurry or clear and moves it to the respective directory.
    Also updates the clear image annotations.
    """
    try:
        image = cv2.imread(cropped_path)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        focus_measure = variance_of_laplacian(gray)
        original_filename = os.path.basename(original_path)

        # Classify image based on focus measure
        if focus_measure < threshold:
            uncropped_dir = uncropped_blurry_images_dir
        else:
            uncropped_dir = uncropped_clear_images_dir
            image_data = next(
                (
                    img
                    for img in annotations["images"]
                    if img["file_name"] == original_filename
                ),
                None,
            )

            if image_data:
                original_clear_annotations["images"].append(image_data)
                img_annotations = [
                    ann
                    for ann in annotations["annotations"]
                    if ann["image_id"] == image_data["id"]
                ]
                original_clear_annotations["annotations"].extend(img_annotations)

        # Move the image to the appropriate directory
        if not os.path.exists(os.path.join(uncropped_dir, original_filename)):
            shutil.copy(original_path, os.path.join(uncropped_dir, original_filename))

    except Exception as e:
        print(f"Error processing {cropped_path}: {e}")


def process_images(output_dir, image_mapping, threshold, annotations, directories):
    """
    Processes and classifies cropped images as blurry or clear based on variance.
    """
    uncropped_blurry_images_dir, uncropped_clear_images_dir = create_output_directories(
        output_dir, directories
    )
    original_clear_annotations = {"images": [], "annotations": []}

    for cropped_path, original_path in image_mapping.items():
        classify_and_move_image(
            cropped_path,
            original_path,
            image_mapping,
            annotations,
            threshold,
            uncropped_blurry_images_dir,
            uncropped_clear_images_dir,
            original_clear_annotations,
        )

    # Save the annotations for clear images
    save_annotations(
        original_clear_annotations,
        uncropped_clear_images_dir,
        "original_clear_annotations.json",
    )

    # Print the results
    print(
        f"Total number of cropped blurry images: {len(os.listdir(uncropped_blurry_images_dir))}"
    )
    print(
        f"Total number of cropped clear images: {len(os.listdir(uncropped_clear_images_dir))}"
    )


def load_and_process_data(mapping_dir, input_dir, output_dir, threshold, directories):
    """
    Loads the image mapping and annotations, then processes images as clear or blurry.
    """
    # Load the image mapping
    image_mapping = load_annotations(mapping_dir, "image_mapping.json")

    # Load the annotations
    annotations = load_annotations(input_dir, "coco_annotations_processed.json")

    # Process the images
    process_images(output_dir, image_mapping, threshold, annotations, directories)

    # Clean up the mapping directory
    delete_directory(mapping_dir)
