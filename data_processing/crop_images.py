import os
import shutil
from PIL import Image
import sys

sys.path.insert(
    0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "utils"))
)
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from utils.helper_functions import (
    load_annotations,
    save_annotations,
    create_output_directories,
)


def crop_image(image, bbox, cropped_img_dir, ann_id, img_id):
    """
    Crop the image based on the given bounding box and save it.
    """
    left, top, width, height = bbox
    right, bottom = left + width, top + height
    cropped_image = image.crop((left, top, right, bottom))

    # Ensure the directory exists before saving
    os.makedirs(cropped_img_dir, exist_ok=True)

    # Create the cropped image filename
    cropped_image_filename = f"{img_id}_{ann_id}_cropped.jpg"
    cropped_image_path = os.path.join(cropped_img_dir, cropped_image_filename)

    # Save the cropped image
    cropped_image.save(cropped_image_path)

    return cropped_image_path


def move_unbounded_image(image_path, empty_img_dir):
    """
    Move images without valid bounding boxes to the 'unbounded' directory.
    """
    # Ensure the directory exists before saving
    os.makedirs(empty_img_dir, exist_ok=True)
    shutil.copy(image_path, os.path.join(empty_img_dir, os.path.basename(image_path)))


def process_crop_image(
    image_path, img_annotations, cropped_img_dir, empty_img_dir, image_mapping
):
    """
    Process and crop images based on annotations and store them in respective directories.
    """
    # Check if the image path is valid
    if not os.path.exists(image_path):
        print(f"Image {os.path.basename(image_path)} not found.")
        return

    # Open the image
    image = Image.open(image_path)

    # Flag to check if the image is unbounded (no valid bounding boxes)
    is_unbounded = True

    # Loop through each image's annotations
    for ann in img_annotations:
        bbox = ann["bbox"]
        left, top, width, height = bbox

        # Process valid bounding boxes only
        if width > 0 and height > 0:
            is_unbounded = False

            # Crop the image and map the cropped path to the original
            cropped_image_path = crop_image(
                image, bbox, cropped_img_dir, ann["id"], ann["image_id"]
            )
            image_mapping[cropped_image_path] = image_path

    # If the image has no valid bounding box, move it to the unbounded directory
    if is_unbounded:
        move_unbounded_image(image_path, empty_img_dir)


def process_image(input_dir, output_dir, directories):
    """
    Process images by loading annotations, cropping images, and saving results.
    """
    # Load the image annotations
    coco_annotation_dict = load_annotations(
        input_dir, "coco_annotations_processed.json"
    )
    images, annotations = (
        coco_annotation_dict["images"],
        coco_annotation_dict["annotations"],
    )

    # Create directories for image storage
    cropped_img_dir, empty_img_dir = create_output_directories(output_dir, directories)

    # Initialize image path mapping dictionary
    image_mapping = {}

    # Process each image
    for img in images:
        image_id = img["id"]
        image_path = os.path.join(input_dir, img["file_name"])

        # Ensure that each image has a corresponding annotation
        img_annotations = [ann for ann in annotations if ann["image_id"] == image_id]

        # Crop the image and map the cropped path to the original
        process_crop_image(
            image_path, img_annotations, cropped_img_dir, empty_img_dir, image_mapping
        )

    # Save the image mappings into a json file
    save_annotations(image_mapping, cropped_img_dir, "image_mapping.json")

    # Count the number of images in each directory
    num_unbounded = len(os.listdir(empty_img_dir))
    num_cropped = len(os.listdir(cropped_img_dir))

    print(f"Total number of cropped images: {num_cropped}")
    print(f"Total number of unbounded images: {num_unbounded}")
