import os
import shutil
from sklearn.model_selection import train_test_split
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'utils')))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'data_processing')))
from utils.helper_functions import create_output_directories, count_dir_imgs



def split_data(valid_dir, invalid_dir, output_dir):
    # Create output directories
    init_directories = ["train", "val", "test"]
    train_test_val_directories = ["valid_imgs", "empty_imgs", "fragmented_imgs", "blurry_imgs"]

    train_path, val_path, test_path = create_output_directories(output_dir, init_directories)

    valid_train_folder_path, empty_imgs_train_folder_path, frag_imgs_train_folder_path, blur_imgs_train_folder_path = create_output_directories(train_path, train_test_val_directories)
    valid_val_folder_path, empty_imgs_val_folder_path, frag_imgs_val_folder_path, blur_imgs_val_folder_path  = create_output_directories(val_path, train_test_val_directories)
    valid_test_folder_path, empty_imgs_test_folder_path, frag_imgs_test_folder_path, blur_imgs_test_folder_path  = create_output_directories(test_path, train_test_val_directories)

    # Gather all image file names from valid and invalid_imgs directories
    valid= [
        f
        for f in os.listdir(os.path.join(valid_dir, "valid_imgs"))
        if f.endswith(".jpg")
    ]

    blurry_imgs= [
        f
        for f in os.listdir(os.path.join(invalid_dir, "blurry_imgs"))
        if f.endswith(".jpg")
    ]
    empty_imgs= [
        f
        for f in os.listdir(os.path.join(invalid_dir, "empty_imgs"))
        if f.endswith(".jpg")
    ]
    fragmented_imgs= [
        f
        for f in os.listdir(os.path.join(invalid_dir, "fragmented_imgs"))
        if f.endswith(".jpg")
    ]


    # Combine valid and invalid images into a single list
    all_images = valid+ empty_imgs+fragmented_imgs+blurry_imgs
    print(len(all_images))

    # Random split for train, validation, and test sets (70% train, 15% val, 15% test)
    train_imgs, temp_imgs = train_test_split(
        all_images, test_size=0.3, random_state=42
    )

    val_imgs, test_imgs = train_test_split(
        temp_imgs, test_size=0.5, random_state=42
    )

    # # Copy images to the respective directories
    def copy_images(img_list, input_dir, dst_folder):
        for img in img_list:
           
            src_path = os.path.join(input_dir, img)
            dst_path = os.path.join(dst_folder, img)

            if not os.path.exists(dst_path):
                shutil.copyfile(src_path, dst_path)

    #Copy training images
    copy_images([img for img in train_imgs if img in fragmented_imgs], os.path.join(invalid_dir, "fragmented_imgs"), frag_imgs_train_folder_path)
    copy_images([img for img in train_imgs if img in blurry_imgs], os.path.join(invalid_dir, "blurry_imgs"), blur_imgs_train_folder_path)
    copy_images([img for img in train_imgs if img in empty_imgs], os.path.join(invalid_dir, "empty_imgs"), empty_imgs_train_folder_path)
    copy_images([img for img in train_imgs if img in valid], os.path.join(valid_dir, "valid_imgs"), valid_train_folder_path)

    # Copy validation images
    copy_images([img for img in val_imgs if img in fragmented_imgs], os.path.join(invalid_dir, "fragmented_imgs"), frag_imgs_val_folder_path)
    copy_images([img for img in val_imgs if img in blurry_imgs], os.path.join(invalid_dir, "blurry_imgs"), blur_imgs_val_folder_path)
    copy_images([img for img in val_imgs if img in empty_imgs], os.path.join(invalid_dir, "empty_imgs"), empty_imgs_val_folder_path)
    copy_images([img for img in val_imgs if img in valid], os.path.join(valid_dir, "valid_imgs"), valid_val_folder_path)

    # Copy test images
    copy_images([img for img in test_imgs if img in fragmented_imgs], os.path.join(invalid_dir, "fragmented_imgs"), frag_imgs_test_folder_path)
    copy_images([img for img in test_imgs if img in blurry_imgs], os.path.join(invalid_dir, "blurry_imgs"), blur_imgs_test_folder_path)
    copy_images([img for img in test_imgs if img in empty_imgs], os.path.join(invalid_dir, "empty_imgs"), empty_imgs_test_folder_path)
    copy_images([img for img in test_imgs if img in valid], os.path.join(valid_dir, "valid_imgs"), valid_test_folder_path)



    return (train_imgs, test_imgs, val_imgs,
            valid_train_folder_path,  valid_val_folder_path,  valid_test_folder_path,
            empty_imgs_train_folder_path, empty_imgs_val_folder_path, empty_imgs_test_folder_path,
            blur_imgs_train_folder_path, blur_imgs_val_folder_path, blur_imgs_test_folder_path,
            frag_imgs_train_folder_path, frag_imgs_val_folder_path, frag_imgs_test_folder_path)
