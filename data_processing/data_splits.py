import os
import shutil
from sklearn.model_selection import train_test_split
import sys
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'utils')))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'data_processing')))
from utils.helper_functions import count_dir_imgs, create_output_directories


def binary_split_data(invalid_dir, valid_dir, output_dir, class_1_name, class_2_name, class_3_name, class_4_name,prev_category):


    if len(prev_category) > 0:
        if len(prev_category) == 1:
            class_1_name = class_2_name
        elif len(prev_category) == 2:
            class_1_name = class_3_name
        elif len(prev_category) == 3:
            class_1_name = class_4_name
            
    # Create output directories
    init_directories = ["train", "val", "test"]
    train_test_val_directories = [class_1_name, "other_imgs"]

    train_path, val_path, test_path = create_output_directories(output_dir, init_directories)

    class_1_train_folder_path, other_imgs_train_folder_path = create_output_directories(train_path, train_test_val_directories)
    class_1_val_folder_path, other_imgs_val_folder_path = create_output_directories(val_path, train_test_val_directories)
    class_1_test_folder_path, other_imgs_test_folder_path = create_output_directories(test_path, train_test_val_directories)

    # # Gather all image file names from each class
    class_1_path = os.path.join(invalid_dir, class_1_name)
    class_2_path = os.path.join(invalid_dir, class_2_name)
    class_3_path = os.path.join(invalid_dir, class_3_name)
    class_4_path = os.path.join(valid_dir, class_4_name)

    class_1_imgs = [img for img in os.listdir(class_1_path) if os.path.isfile(os.path.join(class_1_path, img))]
    class_2_imgs = [img for img in os.listdir(class_2_path) if os.path.isfile(os.path.join(class_2_path, img))]
    class_3_imgs = [img for img in os.listdir(class_3_path) if os.path.isfile(os.path.join(class_3_path, img))]
    class_4_imgs = [img for img in os.listdir(class_4_path) if os.path.isfile(os.path.join(class_4_path, img))]

    # Split and store images from the target classes into train, test, and val sets
    class_1_train_imgs, class_1_temp_imgs = train_test_split(class_1_imgs, test_size=0.3, random_state=42)
    class_1_val_imgs, class_1_test_imgs = train_test_split(class_1_temp_imgs, test_size=0.5, random_state=42)

    class_2_train_imgs, class_2_temp_imgs = train_test_split(class_2_imgs, test_size=0.3, random_state=42)
    class_2_val_imgs, class_2_test_imgs = train_test_split(class_2_temp_imgs, test_size=0.5, random_state=42)

    class_3_train_imgs, class_3_temp_imgs = train_test_split(class_3_imgs, test_size=0.3, random_state=42)
    class_3_val_imgs, class_3_test_imgs = train_test_split(class_3_temp_imgs, test_size=0.5, random_state=42)

    class_4_train_imgs, class_4_temp_imgs = train_test_split(class_4_imgs, test_size=0.3, random_state=42)
    class_4_val_imgs, class_4_test_imgs = train_test_split(class_4_temp_imgs, test_size=0.5, random_state=42)


    def copy_train_val_test_folders(train_val_test_img_category,folder_path,class_path):
        for category,folder in zip(train_val_test_img_category,folder_path):
            for img in category:
                img_path = os.path.join(class_path, img)
                dest_path = os.path.join(folder, img)
                shutil.copyfile(img_path, dest_path)

    # initial data split 
    #if len(prev_category) == 0:      
    # copy class_1 images to the respective train, val, test folders
    train_val_test_img_category =[class_1_train_imgs,class_1_val_imgs,class_1_test_imgs]
    folder_path = [class_1_train_folder_path,class_1_val_folder_path,class_1_test_folder_path]
    copy_train_val_test_folders(train_val_test_img_category,folder_path,class_1_path)

    # copy class_2 images to the respective train, val, test folders
    train_val_test_img_category =[class_2_train_imgs,class_2_val_imgs,class_2_test_imgs]
    folder_path = [other_imgs_train_folder_path,other_imgs_val_folder_path,other_imgs_test_folder_path]
    copy_train_val_test_folders(train_val_test_img_category,folder_path,class_2_path)

    # copy class_3 images to the respective train, val, test folders
    train_val_test_img_category =[class_3_train_imgs,class_3_val_imgs,class_3_test_imgs]
    copy_train_val_test_folders(train_val_test_img_category,folder_path,class_3_path)

    # copy class_4 images to the respective train, val, test folders
    train_val_test_img_category =[class_4_train_imgs,class_4_val_imgs,class_4_test_imgs]
    copy_train_val_test_folders(train_val_test_img_category,folder_path,class_4_path)
    


    return (class_1_train_folder_path, class_1_val_folder_path, class_1_test_folder_path,
            other_imgs_train_folder_path, other_imgs_val_folder_path, other_imgs_test_folder_path)



def multiclass_split_data(valid_dir, invalid_dir, output_dir):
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


def main(): 
    #Define the directories containing the data
    invalid_dir= "dataset/filtered_imgs/invalid_imgs/"
    valid_dir = "dataset/filtered_imgs/"
    

    output_dir = "dataset/data_splits/"

    # Usage
    #rename_images_uniquely(valid_dir)  

    prev_category = [] 

    # Get paths for different data splits
    (class_1_train_folder_path,  class_1_val_folder_path,  class_1_test_folder_path,
            other_imgs_train_folder_path, other_imgs_val_folder_path, other_imgs_test_folder_path) =binary_split_data(invalid_dir, valid_dir, output_dir, "empty_imgs", "blurry_imgs","fragmented_imgs","valid_imgs",prev_category)

    # Count and print images in each directory
    print(f"class_1 Train Images: {count_dir_imgs(class_1_train_folder_path)}")
    print(f"class_1 Validation Images: {count_dir_imgs(class_1_val_folder_path)}")
    print(f"class_1 Test Images: {count_dir_imgs(class_1_test_folder_path)}\n")

    print(f"other_imgs Train Images: {count_dir_imgs(other_imgs_train_folder_path)}")
    print(f"other_imgs Validation Images: {count_dir_imgs(other_imgs_val_folder_path)}")
    print(f"other_imgs Test Images: {count_dir_imgs(other_imgs_test_folder_path)}\n")


    

if __name__ == "__main__":
    main()

