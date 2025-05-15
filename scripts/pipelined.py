import os
import sys
import argparse

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'data_processing')))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'utils')))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'models')))

# sys.path.append('data_processing')
# sys.path.append('models/')
from data_splits import binary_split_data, get_global_split
from helper_functions import count_dir_imgs, delete_directory
from dataloaders import get_data_loaders, get_datasets
from binary_training import train_model
from training_helperFunctions import filter_out_dataloader_imgs

# sys.path.append('data_processing')
# sys.path.append('models/')
# from data_splits import binary_split_data, get_global_split
# from utils.helper_functions import count_dir_imgs, delete_directory
# from models.training_helperFunctions import filter_out_dataloader_imgs
# from dataloaders import get_data_loaders, get_datasets
# from models.binary_training import train_model


def main():
    # Parse command-line arguments
    parser = argparse.ArgumentParser(description="Train a model with optional wandb logging")
    parser.add_argument("--use_wandb", type=bool, default=False, help="Enable wandb logging")
    args = parser.parse_args()
    
    # Define the directories containing the data
    train_dir = "./dataset/data_splits/train"
    val_dir = "./dataset/data_splits/val"

    #delete previous runs misclassified directory
    misclassified_dir = "misclassified_imgs"
    if os.path.exists(misclassified_dir):
        delete_directory(misclassified_dir)
    

    output_dir = "dataset/data_splits/"
    categories = ["empty_imgs","blurry_imgs","fragmented_imgs","valid_imgs"]

    output_file = "scripts/training_results.txt"

    count = 0

    # Remove existing training results file if it exists 
    if os.path.exists(output_file):
        os.remove(output_file)
    
    # Define the directories containing the data
    filtered_dir= "dataset/filtered_imgs/"
    output_dir = "dataset/data_splits/"

    classified = set()

    for cat in categories:
        target_category = cat
        # Get paths for different data splits
        # (target_train_folder_path, target_val_folder_path, target_test_folder_path,
        #         other_imgs_train_folder_path, other_imgs_val_folder_path, other_imgs_test_folder_path) = 
        # binary_split_data(filtered_dir, output_dir, target_category,data_split)

        # # Count and print images in each directory
        # print(f"{cat} Train Images: {count_dir_imgs(target_train_folder_path)}")
        # print(f"{cat} Validation Images: {count_dir_imgs(target_val_folder_path)}")
        # print(f"{cat} Test Images: {count_dir_imgs(target_test_folder_path)}\n")

        # print(f"other_imgs Train Images: {count_dir_imgs(other_imgs_train_folder_path)}")
        # print(f"other_imgs Validation Images: {count_dir_imgs(other_imgs_val_folder_path)}")
        # print(f"other_imgs Test Images: {count_dir_imgs(other_imgs_test_folder_path)}\n")

        # print("---------------------------------------------------------------------------------")

        data_split = get_global_split(filtered_dir)
        # (target_train_folder_path, target_val_folder_path, target_test_folder_path,
        #         other_imgs_train_folder_path, other_imgs_val_folder_path, other_imgs_test_folder_path) = 
        counts = binary_split_data(filtered_dir, output_dir, target_category,data_split)

        # # Count and print images in each directory
        print(f"{cat} Train Images: {(counts['target_counts']['train'])}")
        print(f"{cat} Validation Images: {(counts['target_counts']['val'])}")
        print(f"{cat} Test Images: {(counts['target_counts']['test'])}\n")

        print(f"other_imgs Train Images: {(counts['other_counts']['train'])}")
        print(f"other_imgs Validation Images: {(counts['other_counts']['val'])}")
        print(f"other_imgs Test Images: {(counts['other_counts']['test'])}\n")

        print("---------------------------------------------------------------------------------")


        # Call the function to get the datasets
        train_data, val_data = get_datasets(train_dir, val_dir)

        if count > 0 and count != len(categories)-1:
            train_data = filter_out_dataloader_imgs(train_data,classified)
            val_data = filter_out_dataloader_imgs(val_data,classified)


        # print(f"Number of images in train_data: {len(train_data)}")
        # print(f"Number of images in val_data: {len(val_data)}")
        # Specify the batch size for the data loaders
        batch_size = 64

        # Call the function to get the data loaders
        train_loader, val_loader = get_data_loaders(train_data, val_data, batch_size)

        
        with open(output_file, "a") as f:
            # Write the formatted output to the file
            f.write(f"********************************{cat} results**********************************************\n\n")

        # Train the model and get the loss history
        train_model(train_loader, val_loader, n_epochs=15, use_wandb=args.use_wandb)
       
        count += 1
        classified_dir = "correctly_classified_imgs"
        for img in os.listdir(classified_dir):
            classified.add(img)

        delete_directory(os.path.join("dataset/","data_splits"))
    delete_directory("correctly_classified_imgs")


if __name__ == "__main__":
    main()

