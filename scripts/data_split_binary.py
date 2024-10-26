import os
import shutil
from sklearn.model_selection import train_test_split
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'data_processing')))
from processing_helperFunctions import count_dir_imgs, create_output_directories



def split_data(input_dir, output_dir):
    # Create output directories
    init_directories = ["train", "val", "test"]
    train_test_val_directories = ["fragmented_imgs", "not_fragmented_imgs"]

    train_path, val_path, test_path = create_output_directories(output_dir, init_directories)

    fragmented_imgs_train_folder_path, not_class_imgs_train_folder_path = create_output_directories(train_path, train_test_val_directories)
    fragmented_imgs_val_folder_path, not_class_imgs_val_folder_path = create_output_directories(val_path, train_test_val_directories)
    fragmented_imgs_test_folder_path, not_class_imgs_test_folder_path = create_output_directories(test_path, train_test_val_directories)

    # Gather all image file names from fragmented_imgs and not_class_imgsdirectories
    fragmented_imgs= [
        f
        for f in os.listdir(os.path.join(input_dir, "fragmented_imgs"))
        if f.endswith(".jpg")
    ]


    #Gather all not_class images from the three subdirectories
    not_class_subdirs = ["valid"]
    not_class_imgs = []
    for subdir in not_class_subdirs:
        not_class_imgs.extend([
            f
            for f in os.listdir(os.path.join(input_dir, "not_class_imgs", subdir))
            if f.endswith((".jpg", ".png", ".jpeg"))
        ])

    # Combine validand not_class images into a single list
    all_images = fragmented_imgs+ not_class_imgs

    # Random split for train, validation, and test sets (70% train, 15% val, 15% test)
    train_imgs, temp_imgs = train_test_split(
        all_images, test_size=0.3, random_state=42
    )

    val_imgs, test_imgs = train_test_split(
        temp_imgs, test_size=0.5, random_state=42
    )


    def copy_images(img_list, src_folder, dst_folder, subdirs=None):
        for img in img_list:
            src_path = None
            if img in fragmented_imgs:
                src_path = os.path.join(src_folder, "fragmented_imgs", img)
            elif img in not_class_imgs and subdirs:
                # Find which subdir the image belongs to
                for subdir in subdirs:
                    if img in os.listdir(os.path.join(src_folder, "not_class_imgs", subdir)):
                        src_path = os.path.join(src_folder, "not_class_imgs", subdir, img)
                        break

            if src_path and not os.path.exists(os.path.join(dst_folder, img)):
                shutil.copyfile(src_path, os.path.join(dst_folder, img))

   
    # Copy training images
    copy_images([img for img in train_imgs if img in fragmented_imgs], input_dir, fragmented_imgs_train_folder_path)
    copy_images([img for img in train_imgs if img in not_class_imgs], input_dir, not_class_imgs_train_folder_path, not_class_subdirs)

    # Copy validation images
    copy_images([img for img in val_imgs if img in fragmented_imgs], input_dir, fragmented_imgs_val_folder_path)
    copy_images([img for img in val_imgs if img in not_class_imgs], input_dir, not_class_imgs_val_folder_path, not_class_subdirs)

    # Copy test images
    copy_images([img for img in test_imgs if img in fragmented_imgs], input_dir, fragmented_imgs_test_folder_path)
    copy_images([img for img in test_imgs if img in not_class_imgs], input_dir, not_class_imgs_test_folder_path, not_class_subdirs)


    return (train_imgs, test_imgs, val_imgs,
            fragmented_imgs_train_folder_path,  fragmented_imgs_val_folder_path,  fragmented_imgs_test_folder_path,
            not_class_imgs_train_folder_path, not_class_imgs_val_folder_path, not_class_imgs_test_folder_path)


def main():
    #Define the directories containing the data
    input_dir= "dataset/filtered_imgs/inempty_imgs/"
    input_dir= "dataset/filtered_imgs/"

    output_dir = "dataset/data_splits"
    #empty_dir = "dataset/filtered_imgs/empty_imgs"

    # Usage
    #rename_images_uniquely(valid_dir)

    # Get paths for different data splits
    (train_imgs, test_imgs, val_imgs,
            fragmented_imgs_train_folder_path,  fragmented_imgs_val_folder_path,  fragmented_imgs_test_folder_path,
            not_class_imgs_train_folder_path, not_class_imgs_val_folder_path, not_class_imgs_test_folder_path) = split_data(input_dir, output_dir)

    # Print the number of images in each split
    print(f"\nNumber of Train Images: {len(train_imgs)}")
    print(f"Number of Validation Images: {len(val_imgs)}")
    print(f"Number of Test Images: {len(test_imgs)}\n")

    # Count and print images in each directory
    print(f"fragmented_imgsTrain Images: {count_dir_imgs(fragmented_imgs_train_folder_path)}")
    print(f"fragmented_imgsfragmented_imgsation Images: {count_dir_imgs(fragmented_imgs_val_folder_path)}")
    print(f"fragmented_imgsTest Images: {count_dir_imgs(fragmented_imgs_test_folder_path)}\n")

    print(f"not_class_imgsTrain Images: {count_dir_imgs(not_class_imgs_train_folder_path)}")
    print(f"not_class_imgsValidation Images: {count_dir_imgs(not_class_imgs_val_folder_path)}")
    print(f"not_class_imgsTest Images: {count_dir_imgs(not_class_imgs_test_folder_path)}\n")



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
