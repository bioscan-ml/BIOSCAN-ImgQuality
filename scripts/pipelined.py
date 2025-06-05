import os
import argparse
import yaml
from bioscan_imgfilter.data_processing.data_splits import (
    binary_split_data,
    get_global_split,
)
from bioscan_imgfilter.utils.helper_functions import delete_directory
from bioscan_imgfilter.data_processing.dataloaders import get_data_loaders, get_datasets
from bioscan_imgfilter.models.binary_main_train_eval import main_train_eval
from bioscan_imgfilter.models.train_helper_functions import filter_out_dataloader_imgs


def main():
    # Parse command-line arguments
    parser = argparse.ArgumentParser(
        description="Train a model with optional wandb logging"
    )
    parser.add_argument(
        "--use_wandb", type=bool, default=False, help="Enable wandb logging"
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
    training_results = cfg["global_paths"]["training_results"]

    # Define split ratios
    train_ratio = cfg["global_finetuning_settings"]["train_ratio"]
    val_ratio = cfg["global_finetuning_settings"]["val_ratio"]

    # Define classes
    classes = cfg["global_classes"]["classes"]

    # Specify training params
    batch_size = cfg["global_finetuning_settings"]["batch_size"]
    n_epochs = cfg["global_finetuning_settings"]["n_epochs"]

    # delete previous runs misclassified directory
    misclassified_dir = cfg["global_paths"]["misclassified_dir"]
    if os.path.exists(misclassified_dir):
        delete_directory(misclassified_dir)

    count = 0

    # Remove existing training results file if it exists
    if os.path.exists(training_results):
        os.remove(training_results)

    classified = set()

    for cat in classes:
        target_category = cat

        data_split = get_global_split(input_dir, train_ratio, val_ratio, classes)
        counts = binary_split_data(input_dir, output_dir, target_category, data_split)

        # Call the function to get the datasets
        train_data, val_data = get_datasets(train_dir, val_dir)

        if count > 0 and count != len(classes) - 1:
            train_data = filter_out_dataloader_imgs(train_data, classified)
            val_data = filter_out_dataloader_imgs(val_data, classified)

        # Call the function to get the data loaders
        train_loader, val_loader = get_data_loaders(train_data, val_data, batch_size)

        with open(training_results, "a") as f:
            # Write the formatted output to the file
            f.write(
                f"********************************{cat} results**********************************************\n\n"
            )

        # Train the model and get the loss history
        main_train_eval(train_loader, val_loader, n_epochs, use_wandb=args.use_wandb)

        count += 1
        # classified_dir = "correctly_classified_imgs"
        # for img in os.listdir(classified_dir):
        #     classified.add(img)

        delete_directory(output_dir)
    # delete_directory("correctly_classified_imgs")


if __name__ == "__main__":
    main()
