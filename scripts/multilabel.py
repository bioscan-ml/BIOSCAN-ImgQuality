import argparse
import os
import yaml
from bioscan_imgfilter.models.multilabel_main_train_eval import main_train_eval
from bioscan_imgfilter.data_processing.dataloaders import (
    get_data_loaders,
    get_multilabel_datasets,
)
from bioscan_imgfilter.data_processing.data_splits import (
    copy_to_train_test_val,
    multilabel_split_data,
)
from bioscan_imgfilter.utils.helper_functions import delete_directory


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

    # Define image directories
    input_dir = cfg["global_paths"]["src_dir"]
    output_dir = cfg["global_paths"]["dst_dir"]
    train_dir = cfg["global_paths"]["train_dir"]
    val_dir = cfg["global_paths"]["val_dir"]

    # Define annotation directories
    img_anns = cfg["multilabel"]["img_anns"]
    train_anns_pth = cfg["multilabel"]["train_anns_pth"]
    val_anns_pth = cfg["multilabel"]["val_anns_pth"]
    test_anns_pth = cfg["multilabel"]["test_anns_pth"]

    # Define split ratios
    train_ratio = cfg["global_finetuning_settings"]["train_ratio"]
    val_ratio = cfg["global_finetuning_settings"]["val_ratio"]

    # Specify the batch size for the data loaders
    batch_size = cfg["global_finetuning_settings"]["batch_size"]
    n_epochs = cfg["global_finetuning_settings"]["n_epochs"]
    n_classes = cfg["global_classes"]["n_classes"]

    # delete previous runs misclassified directory
    misclassified_dir = cfg["global_paths"]["misclassified_dir"]
    if os.path.exists(misclassified_dir):
        delete_directory(misclassified_dir)

    # split the data
    train_df, val_df = multilabel_split_data(
        output_dir,
        img_anns,
        train_anns_pth,
        val_anns_pth,
        test_anns_pth,
        train_ratio,
        val_ratio,
    )
    # Copy images to train directory
    count_train_imgs = copy_to_train_test_val(train_df, input_dir, train_dir)
    # Copy images to validation directory
    count_val_imgs = copy_to_train_test_val(val_df, input_dir, val_dir)

    print(f"Total Train Images: {count_train_imgs}")
    print(f"Total Val Images: {count_val_imgs}")

    # get the datasets
    train_data, val_data = get_multilabel_datasets(
        train_anns_pth, val_anns_pth, train_dir, val_dir
    )

    # Call the function to get the data loaders
    train_loader, val_loader = get_data_loaders(train_data, val_data, batch_size)

    # Train the model and get the loss history
    main_train_eval(train_loader, val_loader, n_epochs, n_classes, use_wandb=args.use_wandb)

    delete_directory(output_dir)


if __name__ == "__main__":
    main()
