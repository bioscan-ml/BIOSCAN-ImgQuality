import argparse
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'utils')))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'data_processing')))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'scripts')))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from models.multiclass_training import train_model
from dataloaders import get_data_loaders, get_datasets
from data_splits import multiclass_split_data
from utils.helper_functions import count_dir_imgs, delete_directory

def main():


    ### SPLIT THE DATA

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
            frag_imgs_train_folder_path, frag_imgs_val_folder_path, frag_imgs_test_folder_path) = multiclass_split_data(valid_dir,invalid_dir, output_dir)

    # Print the number of images in each split
    print(f"\nNumber of Train Images: {len(train_imgs)}")
    print(f"Number of Validation Images: {len(val_imgs)}")
    print(f"Number of Test Images: {len(test_imgs)}\n")

    # Count and print images in each directory
    print(f"Valid Trainining Images: {count_dir_imgs(valid_train_folder_path)}")
    print(f"Valid Validation Images: {count_dir_imgs(valid_val_folder_path)}")
    print(f"Valid Test Images: {count_dir_imgs(valid_test_folder_path)}\n")

    print(f"Empty Train Images: {count_dir_imgs(empty_imgs_train_folder_path)}")
    print(f"Empty Validation Images: {count_dir_imgs(empty_imgs_val_folder_path)}")
    print(f"Empty Test Images: {count_dir_imgs(empty_imgs_test_folder_path)}\n")

    print(f"Blurry Train Images: {count_dir_imgs(blur_imgs_train_folder_path)}")
    print(f"Blurry Validation Images: {count_dir_imgs(blur_imgs_val_folder_path)}")
    print(f"Blurry Test Images: {count_dir_imgs(blur_imgs_test_folder_path)}\n")

    print(f"Fragmented Train Images: {count_dir_imgs(frag_imgs_train_folder_path)}")
    print(f"Fragmented Validation Images: {count_dir_imgs(frag_imgs_val_folder_path)}")
    print(f"Fragmented Test Images: {count_dir_imgs(frag_imgs_test_folder_path)}\n")


    #### TRAINING 

    # Parse command-line arguments
    parser = argparse.ArgumentParser(description="Train a model with optional wandb logging")
    parser.add_argument("--use_wandb", type=bool, default=False, help="Enable wandb logging")
    parser.add_argument("--n_classes", type=int, default=3, help="Number of output classes")
    args = parser.parse_args()
    
    # Define the directories containing the data
    train_dir = "./dataset/data_splits/train"
    val_dir = "./dataset/data_splits/val"

    # Call the function to get the datasets
    train_data, val_data = get_datasets(train_dir, val_dir)

    # Specify the batch size for the data loaders
    batch_size = 64
    n_classes = 4
    # Call the function to get the data loaders
    train_loader, val_loader = get_data_loaders(train_data, val_data, batch_size)

    # Train the model and get the loss history
    train_model(train_loader, val_loader, n_classes, use_wandb=args.use_wandb)

    delete_directory(os.path.join("dataset/","data_splits"))


    

    

if __name__ == "__main__":
    main()
