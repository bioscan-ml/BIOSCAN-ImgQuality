import json
import os
import shutil  
import cv2
from PIL import Image
import numpy as np
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'data_processing')))
from utils.helper_functions import create_output_directories, load_annotations, count_dir_imgs, get_directory_specific_annotations, randomly_select_copy_images, save_annotations, rename_dir_files
from fragmentation import detect_edges,too_close_to_edge



# Process images to isolate those with bounding boxes too close to the edges.
def process_images(valid_dir, aug_frag_dir, annotations, margin):
    
    for img in annotations["images"]:
        image_path = os.path.join(valid_dir, img["file_name"])
        edges = detect_edges(image_path)
        image_shape = edges.shape

        img_annotations = [ann for ann in annotations["annotations"] if ann["image_id"] == img["id"]]

        for ann in img_annotations:
            if too_close_to_edge(ann["bbox"], image_shape, margin):

                fragmented_dest = os.path.join(aug_frag_dir, img["file_name"])
                if not os.path.exists(fragmented_dest):
                    shutil.copy(image_path, fragmented_dest)

        
                break

    
    print(f"Total number of fragmented images:", len(os.listdir(aug_frag_dir)))
    print(f"Total number of valid images:", len(os.listdir(valid_dir)))
    return len(os.listdir(aug_frag_dir))
    



def crop_to_fragment(input_dir, crop_margin=10):

    for img_file in os.listdir(input_dir):
        img_path = os.path.join(input_dir, img_file)

        # Load the image
        image = cv2.imread(img_path)
        if image is None:
            print(f"Failed to read image: {img_path}. Skipping...")
            continue

        # Get the original dimensions of the image
        height, width, _ = image.shape

        # Define the cropping margins (a small margin on all sides)
        top = crop_margin
        bottom = height - crop_margin
        left = crop_margin
        right = width - crop_margin

        # Crop the image
        cropped_image = image[top:bottom, left:right]

        # Save the cropped image 
        output_path = os.path.join(input_dir, img_file)
        cv2.imwrite(output_path, cropped_image)
        #print(f"Cropped image saved to: {output_path}")




def blur_image(image_path, output_path, blur_kernel_size=(35, 35)):

    # Check if the image path is valid
    if not os.path.exists(image_path):
        print(f"Image {os.path.basename(image_path)} not found.")
        return

    # Read the image and convert to NumPy array
    image = cv2.imread(image_path)
    if image is None:
        print(f"Failed to load image {image_path}.")
        return

    # Apply Gaussian blur to the entire image
    blurred_image = cv2.GaussianBlur(image, blur_kernel_size, 0)

    # Convert back to PIL image and save
    blurred_image_pil = Image.fromarray(cv2.cvtColor(blurred_image, cv2.COLOR_BGR2RGB))

    blurred_image_pil.save(output_path)



def augment_to_blurry(source_directory, destination_directory, num_images_to_select):

    # Randomly select images to process
    randomly_select_copy_images(source_directory, destination_directory, num_images_to_select)

    for image_file in os.listdir(destination_directory):
        image_path = os.path.join(source_directory, image_file)
        output_path = os.path.join(destination_directory, image_file)

        # Blur the entire image 
        blur_image(image_path, output_path)

import os

def rename_files(input_dir):
    # Iterate over all files in the input directory
    for img_file in os.listdir(input_dir):
        img_path = os.path.join(input_dir, img_file)

        # Skip if it's not a file
        if not os.path.isfile(img_path):
            continue

        # Add "aug_" at the start of the file name
        new_filename = f"aug_{img_file}"
        new_filepath = os.path.join(input_dir, new_filename)

        # Rename the file
        os.rename(img_path, new_filepath)
        print(f"Renamed {img_file} to {new_filename}")




# def main():

#     annotation_dir = "dataset/failed_crop_subset"
#     valid_dir = "dataset/filtered_imgs/valid"
#     output_dir = "dataset/augmented/"
#     augmented_blur_dir = "dataset/augmented/aug_blur"
#     augmented_frag_dir= "dataset/augmented/aug_frag"

#     directories = ["aug_blur", "aug_frag"]

#     # rename the valid image files so they are not confused with the augmented files 
#     #(valid_dir,"valid_")


#     aug_blur_dir,aug_frag_dir  = create_output_directories(output_dir, directories)

#     coco_annotation_dict = load_annotations(annotation_dir, "coco_annotations_processed.json")
#     val_img_annotations = get_directory_specific_annotations(coco_annotation_dict, valid_dir)
#     save_annotations(val_img_annotations,valid_dir, "valid_imgs_annotations.json")


#     margin = 75
#     num_images_to_select = 100
#     process_images(valid_dir, aug_frag_dir, val_img_annotations, margin)
#     crop_to_fragment(aug_frag_dir, crop_margin=10)


#     if len(os.listdir(aug_blur_dir)) == 0:
#         # Process and blur images
#         augment_to_blurry(valid_dir, aug_blur_dir, num_images_to_select)
#         #copy_from_one_dir_to_another(destination_directory, uncropped_blurry_directory)
#         print("Number of blurry images: ", count_dir_imgs(aug_blur_dir))
#     else:
#         print("Number of blurry images: ", count_dir_imgs(aug_blur_dir))
#     rename_files(augmented_blur_dir)
#     rename_files(augmented_frag_dir)


    
    

# if __name__ == "__main__":
#     main()
