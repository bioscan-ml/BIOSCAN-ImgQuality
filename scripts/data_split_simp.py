import os
import shutil
from sklearn.model_selection import train_test_split
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'data_processing')))
from processing_helperFunctions import create_output_directories


import uuid


def split_data(input_dir, output_dir):
    # Create output directories
    init_directories = ["train", "val", "test"]
    train_test_val_directories = ["valid", "invalid_imgs"]

    train_path, val_path, test_path = create_output_directories(output_dir, init_directories)

    valid_train_folder_path, invalid_imgs_train_folder_path = create_output_directories(train_path, train_test_val_directories)
    valid_val_folder_path, invalid_imgs_val_folder_path = create_output_directories(val_path, train_test_val_directories)
    valid_test_folder_path, invalid_imgs_test_folder_path = create_output_directories(test_path, train_test_val_directories)

    # Gather all image file names from valid and invalid_imgsdirectories
    valid= [
        f
        for f in os.listdir(os.path.join(input_dir, "valid"))
        if f.endswith(".jpg")
    ]
    # uncropped_blurry_imgs= [
    #     f
    #     for f in os.listdir(os.path.join(input_dir, "uncropped_blurry_imgs"))
    #     if f.endswith(".jpg")
    # ]

    #Gather all invalid images from the three subdirectories
    invalid_subdirs = ["empty_imgs", "fragmented_imgs","uncropped_blurry_imgs", ]
    invalid_imgs = []
    for subdir in invalid_subdirs:
        invalid_imgs.extend([
            f
            for f in os.listdir(os.path.join(input_dir, "invalid_imgs", subdir))
            if f.endswith((".jpg", ".png", ".jpeg"))
        ])

    # Combine validand invalid images into a single list
    all_images = valid+ invalid_imgs

    # Random split for train, validation, and test sets (70% train, 15% val, 15% test)
    train_imgs, temp_imgs = train_test_split(
        all_images, test_size=0.3, random_state=42
    )

    val_imgs, test_imgs = train_test_split(
        temp_imgs, test_size=0.5, random_state=42
    )

    # # Copy images to the respective directories
    # def copy_images(img_list, src_folder, dst_folder):
    #     for img in img_list:
    #         src_path = os.path.join(src_folder, img)
    #         dst_path = os.path.join(dst_folder, img)
    #         if not os.path.exists(dst_path):
    #             shutil.copyfile(src_path, dst_path)

    def copy_images(img_list, src_folder, dst_folder, subdirs=None):
        for img in img_list:
            src_path = None
            if img in valid:
                src_path = os.path.join(src_folder, "valid", img)
            elif img in invalid_imgs and subdirs:
                # Find which subdir the image belongs to
                for subdir in subdirs:
                    if img in os.listdir(os.path.join(src_folder, "invalid_imgs", subdir)):
                        src_path = os.path.join(src_folder, "invalid_imgs", subdir, img)
                        break

            if src_path and not os.path.exists(os.path.join(dst_folder, img)):
                shutil.copyfile(src_path, os.path.join(dst_folder, img))


    #Copy training images
    # copy_images([img for img in train_imgs if img in fragmented_imgs], os.path.join(input_dir, "fragmented_imgs"), fragmented_imgs_train_folder_path)
    # copy_images([img for img in train_imgs if img in uncropped_blurry_imgs], os.path.join(input_dir, "uncropped_blurry_imgs"), uncropped_blurry_imgs_train_folder_path)

    # # Copy validation images
    # copy_images([img for img in val_imgs if img in fragmented_imgs], os.path.join(input_dir, "fragmented_imgs"), fragmented_imgs_val_folder_path)
    # copy_images([img for img in val_imgs if img in uncropped_blurry_imgs], os.path.join(input_dir, "uncropped_blurry_imgs"), uncropped_blurry_imgs_val_folder_path)

    # # Copy test images
    # copy_images([img for img in test_imgs if img in fragmented_imgs], os.path.join(input_dir, "fragmented_imgs"), fragmented_imgs_test_folder_path)
    # copy_images([img for img in test_imgs if img in uncropped_blurry_imgs], os.path.join(input_dir, "uncropped_blurry_imgs"), uncropped_blurry_imgs_test_folder_path)

    # Copy training images
    copy_images([img for img in train_imgs if img in valid], input_dir, valid_train_folder_path)
    copy_images([img for img in train_imgs if img in invalid_imgs], input_dir, invalid_imgs_train_folder_path, invalid_subdirs)

    # Copy validation images
    copy_images([img for img in val_imgs if img in valid], input_dir, valid_val_folder_path)
    copy_images([img for img in val_imgs if img in invalid_imgs], input_dir, invalid_imgs_val_folder_path, invalid_subdirs)

    # Copy test images
    copy_images([img for img in test_imgs if img in valid], input_dir, valid_test_folder_path)
    copy_images([img for img in test_imgs if img in invalid_imgs], input_dir, invalid_imgs_test_folder_path, invalid_subdirs)


    return (train_imgs, test_imgs, val_imgs,
            valid_train_folder_path,  valid_val_folder_path,  valid_test_folder_path,
            invalid_imgs_train_folder_path, invalid_imgs_val_folder_path, invalid_imgs_test_folder_path)

def count_dir_imgs(directory_path):
    imgs = os.listdir(directory_path)
    count = 0
    for img in imgs:
        if os.path.isfile(os.path.join(directory_path, img)):
            count += 1
    return count

def main():
    # Define the directories containing the data
    #input_dir= "dataset/filtered_imgs/invalid_imgs/"
    input_dir= "dataset/filtered_imgs/"

    output_dir = "dataset/data_splits"
    valid_dir = "dataset/filtered_imgs/valid"

    # Usage
    #rename_images_uniquely(valid_dir)

    # Get paths for different data splits
    (train_imgs, test_imgs, val_imgs,
            valid_train_folder_path,  valid_val_folder_path,  valid_test_folder_path,
            invalid_imgs_train_folder_path, invalid_imgs_val_folder_path, invalid_imgs_test_folder_path) = split_data(input_dir, output_dir)

    # Print the number of images in each split
    print(f"\nNumber of Train Images: {len(train_imgs)}")
    print(f"Number of Validation Images: {len(val_imgs)}")
    print(f"Number of Test Images: {len(test_imgs)}\n")

    # Count and print images in each directory
    print(f"validTrain Images: {count_dir_imgs(valid_train_folder_path)}")
    print(f"validValidation Images: {count_dir_imgs(valid_val_folder_path)}")
    print(f"validTest Images: {count_dir_imgs(valid_test_folder_path)}\n")

    print(f"invalid_imgsTrain Images: {count_dir_imgs(invalid_imgs_train_folder_path)}")
    print(f"invalid_imgsValidation Images: {count_dir_imgs(invalid_imgs_val_folder_path)}")
    print(f"invalid_imgsTest Images: {count_dir_imgs(invalid_imgs_test_folder_path)}\n")



    blur_dir = "dataset/filtered_imgs/invalid_imgs/uncropped_blurry_imgs"
    empty_dir = "dataset/filtered_imgs/invalid_imgs/empty_imgs"
    frag_dir = "dataset/filtered_imgs/invalid_imgs/fragmented_imgs"

    valid_dir = "dataset/filtered_imgs/valid"

    print("Blurry images",count_dir_imgs(blur_dir))
    print("Empty images",count_dir_imgs(empty_dir))
    print("Fragmented images",count_dir_imgs(frag_dir))
    print("Valid images ",count_dir_imgs(valid_dir))

    

if __name__ == "__main__":
    main()
