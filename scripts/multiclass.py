import argparse
import os
from bioscan_imgfilter.models.multiclass_main_train_eval import main_train_eval
from bioscan_imgfilter.data_processing.dataloaders import get_data_loaders, get_datasets
from bioscan_imgfilter.data_processing.data_splits import (
    get_global_split,
    multiclass_split_data,
)
from bioscan_imgfilter.utils.helper_functions import delete_directory
import yaml


def main():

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

    config_path = "bioscan_imgfilter/data_processing/config.yaml"
    with open(config_path, "r") as file:
        cfg = yaml.safe_load(file)

    # define image directories
    input_dir = cfg["global_paths"]["src_dir"]
    output_dir = cfg["global_paths"]["dst_dir"]
    train_dir = cfg["global_paths"]["train_dir"]
    val_dir = cfg["global_paths"]["val_dir"]

    # Define split ratios
    train_ratio = cfg["global_finetuning_settings"]["train_ratio"]
    val_ratio = cfg["global_finetuning_settings"]["val_ratio"]

    # Define finetuning and class settings
    batch_size = cfg["global_finetuning_settings"]["batch_size"]
    n_epochs = cfg["global_finetuning_settings"]["n_epochs"]
    n_classes = cfg["global_classes"]["n_classes"]
    classes = cfg["global_classes"]["classes"]

    # delete previous runs misclassified directory
    misclassified_dir = cfg["global_paths"]["misclassified_dir"]
    if os.path.exists(misclassified_dir):
        delete_directory(misclassified_dir)

    # split the data
    data_split = get_global_split(input_dir, train_ratio, val_ratio, classes)

    # Get paths for different data splits
    counts = multiclass_split_data(input_dir, output_dir, data_split)

    # Call the function to get the datasets
    train_data, val_data = get_datasets(train_dir, val_dir)

    # Call the function to get the data loaders
    train_loader, val_loader = get_data_loaders(train_data, val_data, batch_size)

    # Train the model and get the loss history
    main_train_eval(train_loader, val_loader, n_epochs, n_classes, use_wandb=args.use_wandb)

    delete_directory(output_dir)


if __name__ == "__main__":
    main()
