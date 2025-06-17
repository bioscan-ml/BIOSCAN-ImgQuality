import argparse
import os
from bioscan_imgfilter.models.multilabel_main_train_eval import main_train_eval
from bioscan_imgfilter.data_processing.dataloaders import (
    get_data_loaders,
    get_multilabel_datasets,
)
from bioscan_imgfilter.data_processing.data_splits import (
    get_global_split,
    split_to_csv,
)
from bioscan_imgfilter.models.train_helper_functions import (
    open_config,
    write_training_results,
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
    cfg = open_config(config_path)

    # Define image directories
    input_dir = cfg["global_paths"]["src_dir"]
    output_dir = cfg["global_paths"]["dst_dir"]

    training_results = cfg["global_paths"]["training_results"]

    # Define annotation directories
    img_anns = cfg["multilabel"]["img_anns"]
    train_anns_pth = cfg["global_paths"]["train_anns_pth"]
    val_anns_pth = cfg["global_paths"]["val_anns_pth"]
    test_anns_pth = cfg["global_paths"]["test_anns_pth"]

    # Define split ratios
    train_ratio = cfg["global_finetuning_settings"]["train_ratio"]
    val_ratio = cfg["global_finetuning_settings"]["val_ratio"]

    # Specify the batch size for the data loaders
    batch_size = cfg["global_finetuning_settings"]["batch_size"]
    n_epochs = cfg["global_finetuning_settings"]["n_epochs"]
    n_classes = cfg["global_classes"]["n_classes"]

    # Remove existing training results file if it exists
    if os.path.exists(training_results):
        os.remove(training_results)

    # get data splits
    train_df, val_df, test_df = get_global_split(
        train_ratio, val_ratio, img_anns, output_dir, seed=42
    )

    train_df, val_df, test_df = split_to_csv(
        train_df, val_df, test_df, train_anns_pth, val_anns_pth, test_anns_pth
    )

    # get the datasets
    train_data, val_data = get_multilabel_datasets(
        train_anns_pth, val_anns_pth, input_dir
    )

    # Call the function to get the data loaders
    train_loader, val_loader = get_data_loaders(train_data, val_data, batch_size)

    # Train the model and get the loss history
    results = main_train_eval(
        train_loader, val_loader, n_epochs, use_wandb=args.use_wandb
    )

    write_training_results(training_results, results)

    delete_directory(output_dir)


if __name__ == "__main__":
    main()
