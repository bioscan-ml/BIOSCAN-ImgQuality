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
    move_directory,
    create_output_directories,
)


# Detects edges in an image using Canny edge detection.
def detect_edges(image_path, threshold1=100, threshold2=150):
    image = cv2.imread(image_path)  # read the image
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)  # convert to grayscale
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)  # reduce noise
    edges = cv2.Canny(blurred, threshold1, threshold2)  # apply canny
    return edges


# Checks if a bounding box is too close to the edge of the image.
def too_close_to_edge(bbox, image_shape, margin=1):
    left, top, width, height = bbox
    right, bottom = left + width, top + height
    img_height, img_width = image_shape[:2]
    return (
        left <= margin
        or top <= margin
        or right >= img_width - margin
        or bottom >= img_height - margin
    )


# Checks image size
def is_small_object(bbox, max_width=100, max_height=100):
    width, height = bbox[2:]
    return width < max_width and height < max_height


# Add image and its annotation to fragmented annotations
def add_to_fragmented_annotations(image, annotation):
    fragmented_annotations = {"images": [], "annotations": []}
    fragmented_annotations["images"].append(
        {"id": image["id"], "file_name": image["file_name"]}
    )
    fragmented_annotations["annotations"].append(annotation)


# Helper function to move image to fragmented directory
def move_image_to_fragmented(image_path, fragmented_dir):
    fragmented_dest = os.path.join(fragmented_dir, os.path.basename(image_path))
    if not os.path.exists(fragmented_dest):
        shutil.move(image_path, fragmented_dest)


# Remove image and its annotation from the original annotations
def remove_from_original_annotations(img, ann, original_clear_annotations):
    original_clear_annotations["images"] = [
        image
        for image in original_clear_annotations["images"]
        if image["id"] != img["id"]
    ]
    original_clear_annotations["annotations"] = [
        annotation
        for annotation in original_clear_annotations["annotations"]
        if annotation != ann
    ]


def process_single_image(annotations, uncropped_clear_dir, margin, fragmented_dir):

    original_clear_annotations = annotations.copy()

    # Loop through each image in the annotations.
    for img in annotations["images"]:
        # Construct the path to the current image.
        image_path = os.path.join(uncropped_clear_dir, img["file_name"])
        # Detect edges in the image to help with boundary checking.
        edges = detect_edges(image_path)
        image_shape = edges.shape  # Get the image shape (height, width)

        # Get all annotations associated with the current image.
        img_annotations = [
            ann for ann in annotations["annotations"] if ann["image_id"] == img["id"]
        ]

        # Check each annotation to see if it's too close to the edge and too small.
        for ann in img_annotations:
            if too_close_to_edge(ann["bbox"], image_shape, margin) and is_small_object(
                ann["bbox"]
            ):

                # Detect fragmented images and add it fragmented annotations, move to fragmented directory, remove from original annotations
                add_to_fragmented_annotations(img, ann)
                move_image_to_fragmented(image_path, fragmented_dir)
                remove_from_original_annotations(img, ann, original_clear_annotations)

                # Break after processing the first matching annotation (we handle one per image).
                break


# Process images to isolate those with bounding boxes too close to the edges.
def process_fragmentation_images(input_dir, output_dir, valid_dir, margin, directories):

    # Create output directories for fragmented images.
    directories_paths = create_output_directories(output_dir, directories)
    fragmented_dir = directories_paths[0] if directories_paths else ""

    # Initialize dictionaries to store fragmented and original image annotations.
    fragmented_annotations = {"images": [], "annotations": []}

    if len(os.listdir(fragmented_dir)) == 0:
        annotations = load_annotations(input_dir, "original_clear_annotations.json")

        # Loop through each image in the annotations.
        process_single_image(annotations, input_dir, margin, fragmented_dir)

        # Save the fragmented annotations to a JSON file in the fragmented directory.
        save_annotations(
            fragmented_annotations, fragmented_dir, "fragmented_annotations.json"
        )

        move_directory(input_dir, valid_dir)

    else:
        pass

    # Print statistics on the number of fragmented and valid images.
    print(f"Total number of fragmented images:", len(os.listdir(fragmented_dir)))
    print(f"Total number of valid images:", len(os.listdir(valid_dir)))

    return len(os.listdir(fragmented_dir))
