import os
import shutil
from sklearn.model_selection import train_test_split
import sys
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'utils')))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'data_processing')))
from utils.helper_functions import count_dir_imgs, create_output_directories


import os
import shutil
from sklearn.model_selection import train_test_split
import sys
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'utils')))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'data_processing')))
from utils.helper_functions import count_dir_imgs, create_output_directories, delete_directory


def copy_train_val_test_folders(train_val_test_img_category,folder_path,class_path):
            for category,folder in zip(train_val_test_img_category,folder_path):
                for img in category:
                    img_path = os.path.join(class_path, img)
                    dest_path = os.path.join(folder, img)
                    shutil.copyfile(img_path, dest_path)

def binary_split_data(filtered_dir, output_dir, target_category):
            
            
    # Create output directories
    init_directories = ["train", "val", "test"]
    train_test_val_directories = [target_category, "other_imgs"]

    train_path, val_path, test_path = create_output_directories(output_dir, init_directories)

    target_train_folder_path, other_imgs_train_folder_path = create_output_directories(train_path, train_test_val_directories)
    target_val_folder_path, other_imgs_val_folder_path = create_output_directories(val_path, train_test_val_directories)
    target_test_folder_path, other_imgs_test_folder_path = create_output_directories(test_path, train_test_val_directories)

    categories = ["empty_imgs","blurry_imgs","fragmented_imgs","valid_imgs"]


    # store non-tagret images 
    for cat in categories:
        if cat != target_category:

            #get path
            # if cat == "valid_imgs":
            #     class_path = os.path.join(valid_dir, cat)
            # else:
            class_path = os.path.join(filtered_dir, cat)

            # store category images
            category_imgs = [img for img in os.listdir(class_path) if os.path.isfile(os.path.join(class_path, img))]

            # split images
            category_train_imgs, temp_imgs = train_test_split(category_imgs, test_size=0.3, random_state=42)
            category_val_imgs, category_test_imgs = train_test_split(temp_imgs, test_size=0.5, random_state=42)

            # copy images to their respective train, val, test folders
            train_val_test_img_category =[category_train_imgs,category_val_imgs,category_test_imgs]
            folder_path = [other_imgs_train_folder_path,other_imgs_val_folder_path,other_imgs_test_folder_path]
            copy_train_val_test_folders(train_val_test_img_category,folder_path,class_path)


        #get path
        target_class_path = os.path.join(filtered_dir, target_category)

        # store category images
        target_imgs = [img for img in os.listdir(target_class_path) if os.path.isfile(os.path.join(target_class_path, img))]

        # split images
        target_train_imgs, temp_imgs = train_test_split(target_imgs, test_size=0.3, random_state=42)
        target_val_imgs, target_test_imgs = train_test_split(temp_imgs, test_size=0.5, random_state=42)

        # copy images to their respective train, val, test folders
        train_val_test_img_category =[target_train_imgs,target_val_imgs,target_test_imgs]
        folder_path = [target_train_folder_path,target_val_folder_path,target_test_folder_path]
        copy_train_val_test_folders(train_val_test_img_category,folder_path,target_class_path)



    return (target_train_folder_path, target_val_folder_path, target_test_folder_path,
            other_imgs_train_folder_path, other_imgs_val_folder_path, other_imgs_test_folder_path)


def multiclass_split_data(filtered_dir, output_dir):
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
        for f in os.listdir(os.path.join(filtered_dir, "valid_imgs"))
        if f.endswith(".jpg")
    ]

    blurry_imgs= [
        f
        for f in os.listdir(os.path.join(filtered_dir, "blurry_imgs"))
        if f.endswith(".jpg")
    ]
    empty_imgs= [
        f
        for f in os.listdir(os.path.join(filtered_dir, "empty_imgs"))
        if f.endswith(".jpg")
    ]
    fragmented_imgs= [
        f
        for f in os.listdir(os.path.join(filtered_dir, "fragmented_imgs"))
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
    copy_images([img for img in train_imgs if img in fragmented_imgs], os.path.join(filtered_dir, "fragmented_imgs"), frag_imgs_train_folder_path)
    copy_images([img for img in train_imgs if img in blurry_imgs], os.path.join(filtered_dir, "blurry_imgs"), blur_imgs_train_folder_path)
    copy_images([img for img in train_imgs if img in empty_imgs], os.path.join(filtered_dir, "empty_imgs"), empty_imgs_train_folder_path)
    copy_images([img for img in train_imgs if img in valid], os.path.join(filtered_dir, "valid_imgs"), valid_train_folder_path)

    # Copy validation images
    copy_images([img for img in val_imgs if img in fragmented_imgs], os.path.join(filtered_dir, "fragmented_imgs"), frag_imgs_val_folder_path)
    copy_images([img for img in val_imgs if img in blurry_imgs], os.path.join(filtered_dir, "blurry_imgs"), blur_imgs_val_folder_path)
    copy_images([img for img in val_imgs if img in empty_imgs], os.path.join(filtered_dir, "empty_imgs"), empty_imgs_val_folder_path)
    copy_images([img for img in val_imgs if img in valid], os.path.join(filtered_dir, "valid_imgs"), valid_val_folder_path)

    # Copy test images
    copy_images([img for img in test_imgs if img in fragmented_imgs], os.path.join(filtered_dir, "fragmented_imgs"), frag_imgs_test_folder_path)
    copy_images([img for img in test_imgs if img in blurry_imgs], os.path.join(filtered_dir, "blurry_imgs"), blur_imgs_test_folder_path)
    copy_images([img for img in test_imgs if img in empty_imgs], os.path.join(filtered_dir, "empty_imgs"), empty_imgs_test_folder_path)
    copy_images([img for img in test_imgs if img in valid], os.path.join(filtered_dir, "valid_imgs"), valid_test_folder_path)



    return (train_imgs, test_imgs, val_imgs,
            valid_train_folder_path,  valid_val_folder_path,  valid_test_folder_path,
            empty_imgs_train_folder_path, empty_imgs_val_folder_path, empty_imgs_test_folder_path,
            blur_imgs_train_folder_path, blur_imgs_val_folder_path, blur_imgs_test_folder_path,
            frag_imgs_train_folder_path, frag_imgs_val_folder_path, frag_imgs_test_folder_path)


def main(): 
    #Define the directories containing the data
    filtered_dir= "dataset/filtered_imgs/"
    # valid_dir = "dataset/filtered_imgs/"
    output_dir = "dataset/data_splits/"

    categories = ["empty_imgs","blurry_imgs","fragmented_imgs","valid_imgs"]

    for cat in categories:
        target_category = cat
        # Get paths for different data splits
        (target_train_folder_path, target_val_folder_path, target_test_folder_path,
                other_imgs_train_folder_path, other_imgs_val_folder_path, other_imgs_test_folder_path) = binary_split_data(filtered_dir, output_dir, target_category)

        # Count and print images in each directory
        print(f"{cat} Train Images: {count_dir_imgs(target_train_folder_path)}")
        print(f"{cat} Validation Images: {count_dir_imgs(target_val_folder_path)}")
        print(f"{cat} Test Images: {count_dir_imgs(target_test_folder_path)}\n")

        print(f"other_imgs Train Images: {count_dir_imgs(other_imgs_train_folder_path)}")
        print(f"other_imgs Validation Images: {count_dir_imgs(other_imgs_val_folder_path)}")
        print(f"other_imgs Test Images: {count_dir_imgs(other_imgs_test_folder_path)}\n")

        print("---------------------------------------------------------------------------------")

        delete_directory(os.path.join("dataset/","data_splits"))



if __name__ == "__main__":
    main()

