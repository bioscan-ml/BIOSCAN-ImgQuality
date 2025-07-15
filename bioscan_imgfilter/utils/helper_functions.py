import os
import json
import random
import shutil
from torchvision import transforms
from PIL import Image
import random


# Get annotatiosn from a specific directory
def get_directory_specific_annotations(coco_annotation_dict, destination_directory):

    # Get a list of image files in the destination directory
    image_files_in_dir = os.listdir(destination_directory)

    # Filter images in the COCO annotations that match the files in the directory
    filtered_images = []
    image_ids_in_dir = []

    for image in coco_annotation_dict["images"]:
        if image["file_name"] in image_files_in_dir:
            filtered_images.append(image)
            image_ids_in_dir.append(image["id"])

    # Filter annotations that match the image IDs of the filtered images
    filtered_annotations = []
    for annotation in coco_annotation_dict["annotations"]:
        if annotation["image_id"] in image_ids_in_dir:
            filtered_annotations.append(annotation)

    # Create a new dictionary with the filtered images, annotations, and categories
    filtered_coco_annotations = {
        "images": filtered_images,
        "annotations": filtered_annotations,
        "categories": coco_annotation_dict["categories"],  # Keep categories unchanged
    }

    return filtered_coco_annotations


# Load image annotations
def load_annotations(input_dir, file_name):
    with open(os.path.join(input_dir, file_name)) as f:
        return json.load(f)


# Save updated annotations back to JSON file.
def save_annotations(annotations, output_dir, file_name):
    with open(os.path.join(output_dir, file_name), "w") as f:
        json.dump(annotations, f, indent=4)


# deletes a directory
def delete_directory(path):
    shutil.rmtree(path)


def move_directory(source, dest):
    if not os.path.exists(dest):
        shutil.move(source, dest)


# Creates directories for storing image classes
def create_output_directories(output_dir, directories):

    updated_arr = []

    for dir_name in directories:
        # Construct the full path
        full_path = os.path.join(output_dir, dir_name)

        # Create the directory
        os.makedirs(full_path, exist_ok=True)

        # Assign the created directory path to the variable
        updated_arr.append(full_path)

    # return all directory paths
    return updated_arr


# Count the number of images in the directory
def count_dir_imgs(directory_path):
    imgs = os.listdir(directory_path)
    count = 0
    for img in imgs:
        if os.path.isfile(os.path.join(directory_path, img)):
            count += 1
    return count


# Randomly select and copy images from a directory
def randomly_select_copy_images(
    source_directory, destination_directory, num_images_to_select
):

    # Create the destination directory if it doesn't exist
    if not os.path.exists(destination_directory):
        os.makedirs(destination_directory)

    # List all images in the source directory
    all_images = os.listdir(source_directory)
    current_images = os.listdir(destination_directory)

    if len(current_images) >= num_images_to_select:
        return

    # Randomly select the specified number of images
    selected_images = random.sample(all_images, num_images_to_select)

    # Copy selected images to the destination directory
    for image in selected_images:
        source_path = os.path.join(source_directory, image)
        destination_path = os.path.join(destination_directory, image)
        # Only copy if the image doesn't already exist in the destination directory
        if not os.path.exists(destination_path):
            shutil.copy2(source_path, destination_path)


# AUgment and store the image
def augment_image(image_path, output_dir, num_augmentations=2):
    """Apply a specified number of augmentations to an image and save the augmented images."""
    # Load the image
    image = Image.open(image_path)

    # Define possible augmentations
    augmentations = [
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.RandomRotation(degrees=30),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        transforms.Resize((224, 224)),
        transforms.Pad(padding=[1, 2, 3, 6], fill=3, padding_mode="constant"),
        transforms.Grayscale(num_output_channels=1),
    ]

    base_name = os.path.basename(image_path)
    name, ext = os.path.splitext(base_name)

    for i in range(num_augmentations):
        # Randomly select a subset of augmentations to apply
        selected_transforms = random.sample(
            augmentations, k=random.randint(1, len(augmentations))
        )
        transform_chain = transforms.Compose(selected_transforms)

        # Convert PIL image to tensor, apply transformations, and convert back to PIL image
        image_tensor = transforms.ToTensor()(image)
        augmented_image_tensor = transform_chain(image_tensor)
        augmented_image = transforms.ToPILImage()(augmented_image_tensor)

        # Save the augmented image
        augmented_image_path = os.path.join(output_dir, f"{name}_aug_{i+1}{ext}")
        augmented_image.save(augmented_image_path)


# Remove duplicate images within a directory
def remove_duplicate_files_in_dirs(input_dir, output_dir):
    print("original dir length: ", len(os.listdir(output_dir)))
    for img in os.listdir(input_dir):
        img_path = os.path.join(input_dir, img)
        filename = os.path.basename(img_path)

        # Check if the file exists in the output  directory
        if filename in os.listdir(output_dir):
            output_img_path = os.path.join(output_dir, filename)

            # Delete the matching file from the output directory
            if os.path.isfile(output_img_path):
                os.remove(output_img_path)

    print("filtered output dir length: ", len(os.listdir(output_dir)))
    print("filtered input dir length: ", len(os.listdir(input_dir)))


# rename files in a directory
def rename_dir_files(input_dir, prefix):
    # Iterate over all files in the input directory
    for img in os.listdir(input_dir):
        # Create the full path of the original file
        original_file = os.path.join(input_dir, img)

        # Check if it's a file (not a directory)
        if os.path.isfile(original_file):
            # Create the new filename
            new_file_name = f"{prefix}_{img}"
            new_file_path = os.path.join(input_dir, new_file_name)

            # Rename the file
            os.rename(original_file, new_file_path)


def find_and_display_image(image_name, root_dir):
    found = False

    for dirpath, _, filenames in os.walk(root_dir):
        for filename in filenames:
            if filename == image_name:
                image_path = os.path.join(dirpath, filename)
                print(f"Found: {image_path}")

                # Display the image
                img = Image.open(image_path)
                plt.imshow(img)
                plt.axis("off")
                plt.title(image_name)
                plt.show()

                found = True
                return  # Stop after first match

    if not found:
        print(f"{image_name} not found in {root_dir}")
        

def main():
    input_dir = "dataset/filtered_imgs/invalid_imgs/fragmented_imgs"
    output_dir = "dataset/filtered_imgs/valid_imgs"
    directory_path = "dataset/test_imgs/cropped_zero_px"
    # remove_duplicate_files_in_dirs(input_dir, output_dir)
    print(count_dir_imgs(directory_path))


if __name__ == "__main__":
    main()
