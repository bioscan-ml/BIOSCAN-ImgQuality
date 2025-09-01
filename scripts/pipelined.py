import os
import argparse

import pandas as pd
from sklearn.metrics import confusion_matrix
from bioscan_imgfilter.data_processing.one_hot_encode_annotations import binary_annotate_data, write_multiclass_binary_anns_csv, model_id_to_class_map

from bioscan_imgfilter.data_processing.annotate_data import (
    update_annotation_labels_and_filter_val,
)
from bioscan_imgfilter.data_processing.data_splits import (
    get_global_split,
    split_to_csv,
)
from bioscan_imgfilter.utils.helper_functions import delete_directory
from bioscan_imgfilter.data_processing.dataloaders import (
    get_data_loaders,
    get_single_label_datasets,
)
from bioscan_imgfilter.models.binary_main_train_eval import main_train_eval
from bioscan_imgfilter.models.train_helper_functions import (
    assign_labels,
    compute_metrics,
    open_config,
)


def main():
    # Parse command-line arguments
    parser = argparse.ArgumentParser(
        description="Train a model with optional wandb logging"
    )
    parser.add_argument(
        "--use_wandb", type=bool, default=False, help="Enable wandb logging"
    )

    args = parser.parse_args()

    config_path = "config.yaml"
    cfg = open_config(config_path)

    # Define image directories
    input_dir = cfg["global_paths"]["bioscan_5m_imgs"]
    output_dir = cfg["global_paths"]["dst_dir"]
    training_results = cfg["global_paths"]["training_results"]

    # Define split ratios
    train_ratio = cfg["global_finetuning_settings"]["train_ratio"]
    val_ratio = cfg["global_finetuning_settings"]["val_ratio"]

    # Define classes
    classes = cfg["global_classes"]["classes"]

    # Specify training params
    batch_size = cfg["global_finetuning_settings"]["batch_size"]
    n_epochs = cfg["global_finetuning_settings"]["n_epochs"]

    # Define annotations
    img_anns = cfg["binary"]["img_anns"]
    train_anns_pth = cfg["global_paths"]["train_anns_pth"]
    val_anns_pth = cfg["global_paths"]["val_anns_pth"]
    test_anns_pth = cfg["global_paths"]["test_anns_pth"]
    cls_label_map = cfg["global_classes"]["class_label_map"]

    binary_anns_csv = "/localhome/mga113/Documents/Mrinal_2024/BIOSCAN_imgfilter/dataset/metadata/failed_crop_binary_anns.csv"
    failed_crop_imgs_json_pth = "/localhome/mga113/Documents/Mrinal_2024/BIOSCAN_imgfilter/dataset/metadata/failed_crop_verifications.json"


    # Remove existing training results file if it exists
    if os.path.exists(training_results):
        os.remove(training_results)

    count = 0
    classified = []
    true_labels = []
    pred_labels = []

    ann_splits = [train_anns_pth, val_anns_pth, test_anns_pth]

    # Split data
    # binary_annotate_data(input_dir, img_anns, classes, classes[0])

    id_to_class_map = model_id_to_class_map(failed_crop_imgs_json_pth, multilabel_mode =  False)

    # Get data annotations
    annotations = binary_annotate_data(input_dir, classes, id_to_class_map, classes[0])

    write_multiclass_binary_anns_csv(annotations, binary_anns_csv)



    train_df, val_df, test_df = get_global_split(
        train_ratio, val_ratio, img_anns, output_dir, seed=42
    )
    train_df, val_df, test_df = split_to_csv(
        train_df, val_df, test_df, train_anns_pth, val_anns_pth, test_anns_pth
    )

    id_to_class_map = model_id_to_class_map(failed_crop_imgs_json_pth, multilabel_mode =  False)

    for i in range(1, len(classes)):

        if count > 0:
            # Change annotations to remove previously classified images and binary annotate the next class 
            update_annotation_labels_and_filter_val(
                ann_splits, id_to_class_map, val_anns_pth, classified, classes[i]
            )

        # Get the datasets
        train_data, val_data = get_single_label_datasets(
            train_anns_pth, val_anns_pth, input_dir
        )

        # Call the function to get the data loaders
        train_loader, val_loader = get_data_loaders(train_data, val_data, batch_size)

        print(f"Imgs in Val Data: {len(val_data)}")

        # Train the model and get the loss history
        results = main_train_eval(
            train_loader,
            val_loader,
            n_epochs,
            mode="pipelined",
            use_wandb=args.use_wandb,
        )

        # Get the classified img paths, predicted, and true labels
        classified_pth_pred_true = list(results["best_classified_imgs"])

        # Get the classified img paths
        classified += [r["path"] for r in classified_pth_pred_true]

        # Assign imgs their corresponding labels
        true_labels, pred_labels = assign_labels(
            classified_pth_pred_true, count, true_labels, pred_labels, cls_label_map
        )

        count += 1

    # Get the remaining img paths, predicted, and true labels
    unclassified_pth_pred_true = list(results["best_unclassified_imgs"])

    # Assign imgs their corresponding labels
    true_labels, pred_labels = assign_labels(
        unclassified_pth_pred_true, count, true_labels, pred_labels, cls_label_map
    )

    unique_labels = sorted(set(true_labels) | set(pred_labels))
    print("unique labels: ", unique_labels)
    cm = confusion_matrix(true_labels, pred_labels, labels=unique_labels)
    val_conf_matrix, val_class_report = compute_metrics(
        true_labels, pred_labels, inclusive_cls=False
    )

    with open(training_results, "a") as f:
        # Write the formatted output to the file
        f.write(
            f"\nConf Matrix: \n{val_conf_matrix} \n\n"
            f"Class Report: \n{val_class_report} \n\n"
        )

    print(cm)

    delete_directory(output_dir)
    os.remove(img_anns)


if __name__ == "__main__":
    main()
