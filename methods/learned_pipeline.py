import os
import shutil
import sys


sys.path.append('data_processing')
sys.path.append('scripts/')
from data_split_binary import split_data
from processing_helperFunctions import count_dir_imgs, create_output_directories, delete_directory
from training_helperFunctions import add_class_1_imgs

import argparse
sys.path.append("data_processing/")
sys.path.append("scripts/")


def main(): 
    #Define the directories containing the data
    invalid_dir= "dataset/filtered_imgs/invalid_imgs/"
    valid_dir = "dataset/filtered_imgs/"
    

    output_dir = "dataset/data_splits/"
    invalid_categories = ["empty_imgs","blurry_imgs","fragmented_imgs"]

    output_file = "scripts/training_results.txt"


    # Remove existing training results file if it exists 
    if os.path.exists(output_file):
        os.remove(output_file)

    not_class_1_imgs_arr = []
    prev_category = []

    
    for category in invalid_categories:
        # Get paths for different data splits
        (class_1_train_folder_path,  class_1_val_folder_path,  class_1_test_folder_path,
                other_imgs_train_folder_path, other_imgs_val_folder_path, other_imgs_test_folder_path) = split_data(invalid_dir, valid_dir, output_dir,"empty_imgs","blurry_imgs","fragmented_imgs","valid_imgs",prev_category)


        print(f"{category} Train Images: {count_dir_imgs(class_1_train_folder_path)}")
        print(f"{category} class_1 Validation Images: {count_dir_imgs(class_1_val_folder_path)}")
        print(f"{category} class_1 Test Images: {count_dir_imgs(class_1_test_folder_path)}\n")

        print(f"other_imgs Train Images: {count_dir_imgs(other_imgs_train_folder_path)}")
        print(f"other_imgs Validation Images: {count_dir_imgs(other_imgs_val_folder_path)}")
        print(f"other_imgs Test Images: {count_dir_imgs(other_imgs_test_folder_path)}\n")


        from dataloaders import get_data_loaders, get_datasets
        from training import train_model


        # Parse command-line arguments
        parser = argparse.ArgumentParser(description="Train a model with optional wandb logging")
        parser.add_argument("--use_wandb", type=bool, default=False, help="Enable wandb logging")
        args = parser.parse_args()
        
        # # Define the directories containing the data
        train_dir = "./dataset/data_splits/train"
        val_dir = "./dataset/data_splits/val/"

        # # Call the function to get the datasets
        train_data, val_data = get_datasets(train_dir, val_dir)
     

        # # Specify the batch size for the data loaders
        batch_size = 64

        # Call the function to get the data loaders
        train_loader, val_loader = get_data_loaders(train_data, val_data, batch_size)

        # Train the model and get the loss history

        with open(output_file, "a") as f:
            # Write the formatted output to the file
            f.write(f"********************************{category} results**********************************************\n\n")

        not_class_1_imgs = train_model(train_loader, val_loader,category,val_dir,"other_imgs",val_data, use_wandb=args.use_wandb)

        # stores all images that are not classified as an invalid category 
        # classified_img_dir = create_output_directories(dest_dir,["classified_imgs"])
        # classified_img_path = ""
        # class_1_imgs = [img for img in os.listdir(not_class_1_imgs) if os.path.isfile(os.path.join(class_1_path, img))]


        # dest_dir = "dataset/"
        # for img in not_class_1_imgs:
        #     not_class_1_imgs_arr.append(img)
        #     print(img)

        #     classified_img_dir = create_output_directories(dest_dir,["classified_imgs"])

        #     shutil.copy(str(img), os.path.join(classified_img_dir, os.path.basename(img)))


        #add_to_other_imgs = (add_class_1_imgs(not_class_1_imgs, other_imgs_val_folder_path))

        prev_category.append(category)
        

        delete_directory(os.path.join("dataset/","data_splits"))



if __name__ == "__main__":
    main()


