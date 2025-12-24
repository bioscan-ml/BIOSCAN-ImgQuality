import os
import json
import shutil
from torchvision import transforms
from PIL import Image
import random
import matplotlib.pyplot as plt
from bioscan_imgquality.models.train_helper_functions import open_config


# Load image annotations
def load_annotations(input_dir, file_name):
    with open(os.path.join(input_dir, file_name)) as f:
        return json.load(f)

def copy_sample_imgs(input_imgs, sample_json, dest_dir):
    # Load the sample data
    with open(sample_json, "r") as f:
        sample_data = json.load(f)

    # Create destination directory
    os.makedirs(dest_dir, exist_ok=True)

    # Extract IDs from the JSON (it's a list of objects)
    sample_ids = {item["id"] for item in sample_data}
    print(f"Looking for {len(sample_ids)} sample images")

    copied_count = 0
    
    # Walk through the input directory
    for dirpath, _, filenames in os.walk(input_imgs):
        for img in filenames:
            # Skip non-image files
            if not img.lower().endswith(('.jpg', '.jpeg', '.png')):
                continue
                
            img_name = os.path.splitext(img)[0]
            
            # Check if this image ID is in our sample list
            if img_name in sample_ids:
                img_path = os.path.join(dirpath, img)
                dest_path = os.path.join(dest_dir, img)  # Fixed: was undefined
                
                shutil.copy(img_path, dest_path)
                copied_count += 1
                print(f"Copied: {img} -> {dest_path}")
    
    print(f"Copied {copied_count} images to {dest_dir}")
    

def move_directory(source, dest):
    if not os.path.exists(dest):
        shutil.move(source, dest)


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


# Augment and store the image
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


def rename_files(input_dir):
    # Iterate over all files in the input directory
    for img_file in os.listdir(input_dir):
        img_path = os.path.join(input_dir, img_file)

        needs_renaming = False

        # Skip if it's not a file
        if not os.path.isfile(img_path):
            continue

        # If filename starts with "valid", strip out the "valid__valid__" prefix
        if img_file.startswith("aug_aug_"):
            new_filename = img_file.replace("aug_", "", 1)
            new_filepath = os.path.join(input_dir, new_filename)
            needs_renaming = True

        if img_file.startswith("valid__valid__"):
            new_filename = img_file.replace("valid__valid__", "", 1)
            new_filepath = os.path.join(input_dir, new_filename)
            needs_renaming = True

        if needs_renaming:

            # Rename the file
            os.rename(img_path, new_filepath)
            print(f"Renamed {img_file} > {new_filename}")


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
                print(image_path)

                plt.show()

                found = True
                return  # Stop after first match

    if not found:
        print(f"{image_name} not found in {root_dir}")


def main():

    config_path = "config.yaml"
    cfg = open_config(config_path)

    directory_path = cfg["sample_classes"]["sample_data"]
    # remove_duplicate_files_in_dirs(input_dir, output_dir)
    print(count_dir_imgs(directory_path))

    bioscan_5m_imgs = cfg["global_paths"]["bioscan_5m_imgs"]
    bioscan_5m_metadata = cfg["global_paths"]["bioscan_5m_metadata"]
    classes = cfg["global_classes"]["classes"]
    sample_json = cfg["sample_classes"]["sample_imgs_json_pth"]
    dest_dir = cfg["sample_classes"]["sample_data"]

    train_dirs = "dataset/training"

    # get_imgs_as_json(train_dirs, classes)

    # img_name = ".jpg"
    # find_and_display_image(img_name, bioscan_5m_imgs)
    # copy_sample_imgs(bioscan_5m_imgs, sample_json, dest_dir)


if __name__ == "__main__":
    main()
