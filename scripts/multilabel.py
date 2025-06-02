import argparse
import os
from bioscan_imgfilter.models.multilabel_training import train_model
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

    # delete previous runs misclassified directory
    misclassified_dir = "misclassified_imgs"
    if os.path.exists(misclassified_dir):
        delete_directory(misclassified_dir)

    # Get paths for different data splits
    src_dir = "dataset/filtered_imgs/"
    output_dir = "dataset/data_splits/"
    img_anns = "dataset/annotations.csv"
    train_anns_pth = "dataset/data_splits/train/train_annotations.csv"
    val_anns_pth = "dataset/data_splits/val/val_annotations.csv"
    test_ann_pth = "./dataset/data_splits/test_annotations.csv"
    train_dir = "./dataset/data_splits/train"
    val_dir = "./dataset/data_splits/val"

    # split the data
    train_df, val_df = multilabel_split_data(
        output_dir, img_anns, train_anns_pth, val_anns_pth,test_ann_pth,train_ratio=0.70,val_ratio=0.3
    )
    # Copy images to train directory
    count_train_imgs = copy_to_train_test_val(train_df, src_dir, train_dir)
    # Copy images to validation directory
    count_val_imgs = copy_to_train_test_val(val_df, src_dir, val_dir)

    print(f"Total Train Images: {count_train_imgs}")
    print(f"Total Val Images: {count_val_imgs}")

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

    # get the datasets
    train_data, val_data = get_multilabel_datasets(
        train_anns_pth, val_anns_pth, train_dir, val_dir
    )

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
