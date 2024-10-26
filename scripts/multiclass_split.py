import os
import shutil
from sklearn.model_selection import train_test_split
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'data_processing')))
from processing_helperFunctions import create_output_directories



def split_data(valid_dir, invalid_dir, output_dir):
    # Create output directories
    init_directories = ["train", "val", "test"]
    train_test_val_directories = ["valid", "empty_imgs", "fragmented_imgs", "uncropped_blurry_imgs"]

    train_path, val_path, test_path = create_output_directories(output_dir, init_directories)

    valid_train_folder_path, empty_imgs_train_folder_path, frag_imgs_train_folder_path, blur_imgs_train_folder_path = create_output_directories(train_path, train_test_val_directories)
    valid_val_folder_path, empty_imgs_val_folder_path, frag_imgs_val_folder_path, blur_imgs_val_folder_path  = create_output_directories(val_path, train_test_val_directories)
    valid_test_folder_path, empty_imgs_test_folder_path, frag_imgs_test_folder_path, blur_imgs_test_folder_path  = create_output_directories(test_path, train_test_val_directories)

    # Gather all image file names from valid and invalid_imgsdirectories
    valid= [
        f
        for f in os.listdir(os.path.join(valid_dir, "valid"))
        if f.endswith(".jpg")
    ]

    uncropped_blurry_imgs= [
        f
        for f in os.listdir(os.path.join(invalid_dir, "uncropped_blurry_imgs"))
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


    # Combine validand invalid images into a single list
    all_images = valid+ empty_imgs+fragmented_imgs+uncropped_blurry_imgs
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

    # fragmented_train_images = []

    # # Step 2: Loop through all images in the training set
    # for image in train_imgs:
    #     # Step 3: Check if the image is in the fragmented images list
    #     if image in fragmented_imgs:
    #         # Step 4: Add the image to the fragmented_train_images list
    #         fragmented_train_images.append(image)

    #     # Step 5: Define the folder where fragmented images are located
    # fragmented_images_folder = os.path.join(invalid_dir, "fragmented_imgs")

    # # Step 6: Copy the fragmented images to the training folder for fragmented images
    # copy_images(fragmented_train_images, fragmented_images_folder, frag_imgs_train_folder_path)

    

    #Copy training images
    copy_images([img for img in train_imgs if img in fragmented_imgs], os.path.join(invalid_dir, "fragmented_imgs"), frag_imgs_train_folder_path)
    copy_images([img for img in train_imgs if img in uncropped_blurry_imgs], os.path.join(invalid_dir, "uncropped_blurry_imgs"), blur_imgs_train_folder_path)
    copy_images([img for img in train_imgs if img in empty_imgs], os.path.join(invalid_dir, "empty_imgs"), empty_imgs_train_folder_path)
    copy_images([img for img in train_imgs if img in valid], os.path.join(valid_dir, "valid"), valid_train_folder_path)

    # Copy validation images
    copy_images([img for img in val_imgs if img in fragmented_imgs], os.path.join(invalid_dir, "fragmented_imgs"), frag_imgs_val_folder_path)
    copy_images([img for img in val_imgs if img in uncropped_blurry_imgs], os.path.join(invalid_dir, "uncropped_blurry_imgs"), blur_imgs_val_folder_path)
    copy_images([img for img in val_imgs if img in empty_imgs], os.path.join(invalid_dir, "empty_imgs"), empty_imgs_val_folder_path)
    copy_images([img for img in val_imgs if img in valid], os.path.join(valid_dir, "valid"), valid_val_folder_path)

    # Copy test images
    copy_images([img for img in test_imgs if img in fragmented_imgs], os.path.join(invalid_dir, "fragmented_imgs"), frag_imgs_test_folder_path)
    copy_images([img for img in test_imgs if img in uncropped_blurry_imgs], os.path.join(invalid_dir, "uncropped_blurry_imgs"), blur_imgs_test_folder_path)
    copy_images([img for img in test_imgs if img in empty_imgs], os.path.join(invalid_dir, "empty_imgs"), empty_imgs_test_folder_path)
    copy_images([img for img in test_imgs if img in valid], os.path.join(valid_dir, "valid"), valid_test_folder_path)



    return (train_imgs, test_imgs, val_imgs,
            valid_train_folder_path,  valid_val_folder_path,  valid_test_folder_path,
            empty_imgs_train_folder_path, empty_imgs_val_folder_path, empty_imgs_test_folder_path,
            blur_imgs_train_folder_path, blur_imgs_val_folder_path, blur_imgs_test_folder_path,
            frag_imgs_train_folder_path, frag_imgs_val_folder_path, frag_imgs_test_folder_path)

def count_dir_imgs(directory_path):
    imgs = os.listdir(directory_path)
    count = 0
    for img in imgs:
        if os.path.isfile(os.path.join(directory_path, img)):
            count += 1
    return count

def main():
    # Define the directories containing the data
    invalid_dir= "dataset/filtered_imgs/invalid_imgs/"
    #input_dir= "dataset/filtered_imgs/"

    output_dir = "dataset/data_splits/"
    valid_dir = "dataset/filtered_imgs/"


    # Get paths for different data splits
    (train_imgs, test_imgs, val_imgs,
            valid_train_folder_path,  valid_val_folder_path,  valid_test_folder_path,
            empty_imgs_train_folder_path, empty_imgs_val_folder_path, empty_imgs_test_folder_path,
            blur_imgs_train_folder_path, blur_imgs_val_folder_path, blur_imgs_test_folder_path,
            frag_imgs_train_folder_path, frag_imgs_val_folder_path, frag_imgs_test_folder_path) = split_data(valid_dir,invalid_dir, output_dir)

    # Print the number of images in each split
    print(f"\nNumber of Train Images: {len(train_imgs)}")
    print(f"Number of Validation Images: {len(val_imgs)}")
    print(f"Number of Test Images: {len(test_imgs)}\n")

    # Count and print images in each directory
    print(f"valid Train Images: {count_dir_imgs(valid_train_folder_path)}")
    print(f"valid Validation Images: {count_dir_imgs(valid_val_folder_path)}")
    print(f"valid Test Images: {count_dir_imgs(valid_test_folder_path)}\n")

    print(f"empty Train Images: {count_dir_imgs(empty_imgs_train_folder_path)}")
    print(f"empty Validation Images: {count_dir_imgs(empty_imgs_val_folder_path)}")
    print(f"empty Test Images: {count_dir_imgs(empty_imgs_test_folder_path)}\n")

    print(f"Blur Train Images: {count_dir_imgs(blur_imgs_train_folder_path)}")
    print(f"Blur Validation Images: {count_dir_imgs(blur_imgs_val_folder_path)}")
    print(f"Blur Test Images: {count_dir_imgs(blur_imgs_test_folder_path)}\n")

    print(f"Frag Train Images: {count_dir_imgs(frag_imgs_train_folder_path)}")
    print(f"Frag Validation Images: {count_dir_imgs(frag_imgs_val_folder_path)}")
    print(f"Frag Test Images: {count_dir_imgs(frag_imgs_test_folder_path)}\n")
    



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
