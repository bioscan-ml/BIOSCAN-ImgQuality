import argparse
import os
import sys

sys.path.insert(
    0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "utils"))
)
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(
    0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data_processing"))
)
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(
    0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "scripts"))
)
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from models.multiclass_training import train_model
from dataloaders import get_data_loaders, get_datasets
from data_processing.data_splits import get_global_split, multiclass_split_data
from utils.helper_functions import delete_directory


def main():

    ### SPLIT THE DATA

    output_dir = "dataset/data_splits/"
    filtered_dir = "dataset/filtered_imgs/"

    # delete previous runs misclassified directory
    misclassified_dir = "misclassified_imgs"
    if os.path.exists(misclassified_dir):
        delete_directory(misclassified_dir)

    data_split = get_global_split(filtered_dir)

    # Get paths for different data splits
    counts = multiclass_split_data(filtered_dir, output_dir, data_split)

    # # Count and print images in each directory
    print(f"Empty Train Images: {counts['train']['empty']}")
    print(f"Empty Validation Images: {counts['val']['empty']}")
    print(f"Empty Test Images: {counts['test']['empty']}\n")

    print(f"Blurry Train Images: {counts['train']['blurry']}")
    print(f"Blurry Validation Images: {counts['val']['blurry']}")
    print(f"Blurry Test Images: {counts['test']['blurry']}\n")

    print(f"Fragmented Train Images: {counts['train']['fragmented']}")
    print(f"Fragmented Validation Images: {counts['val']['fragmented']}")
    print(f"Fragmented Test Images: {counts['test']['fragmented']}\n")

    print(f"Valid Train Images: {counts['train']['valid']}")
    print(f"Valid Validation Images: {counts['val']['valid']}")
    print(f"Valid Test Images: {counts['test']['valid']}\n")

    #### TRAINING

    # Parse command-line arguments
    parser = argparse.ArgumentParser(
        description="Train a model with optional wandb logging"
    )
    parser.add_argument(
        "--use_wandb", type=bool, default=False, help="Enable wandb logging"
    )
    parser.add_argument(
        "--n_classes", type=int, default=3, help="Number of output classes"
    )
    args = parser.parse_args()

    # Define the directories containing the data
    train_dir = "./dataset/data_splits/train"
    val_dir = "./dataset/data_splits/val"

    # Call the function to get the datasets
    train_data, val_data = get_datasets(train_dir, val_dir)

    # Specify the batch size for the data loaders
    batch_size = 64
    n_epochs = 15
    n_classes = 4
    # Call the function to get the data loaders
    train_loader, val_loader = get_data_loaders(train_data, val_data, batch_size)

    # Train the model and get the loss history
    train_model(train_loader, val_loader, n_epochs, n_classes, use_wandb=args.use_wandb)

    delete_directory(os.path.join("dataset/", "data_splits"))


if __name__ == "__main__":
    main()
