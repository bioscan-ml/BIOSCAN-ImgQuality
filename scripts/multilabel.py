import argparse
import csv
import json
import os
import tempfile
from collections import defaultdict
from bioscan_imgquality.models.multilabel_main_train_eval import main_train_eval
from bioscan_imgquality.data_processing.dataloaders import (
    get_data_loaders,
    get_multilabel_datasets,
)
from bioscan_imgquality.data_processing.data_splits import (
    get_global_split,
    split_to_csv,
)
from bioscan_imgquality.models.train_helper_functions import (
    open_config,
    write_training_results,
)


def annotations_json_to_csv(json_path, output_csv, classes):
    """Convert backend records into the one-hot CSV used by the pipeline."""
    with open(json_path, "r") as f:
        records = json.load(f)

    if not isinstance(records, list):
        raise ValueError("Annotation JSON must contain a list of records")

    id_to_classes = defaultdict(set)
    for index, record in enumerate(records):
        if not isinstance(record, dict) or "id" not in record or "type" not in record:
            raise ValueError(
                f"Annotation record {index} must contain 'id' and 'type' fields"
            )
        if not isinstance(record["type"], list):
            raise ValueError(f"Annotation record {index} field 'type' must be a list")

        unknown_classes = set(record["type"]) - set(classes)
        if unknown_classes:
            raise ValueError(
                f"Annotation record {index} contains unknown labels: "
                f"{sorted(unknown_classes)}"
            )

        id_to_classes[str(record["id"])].update(record["type"])

    with open(output_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id"] + classes)
        for image_id, image_classes in id_to_classes.items():
            writer.writerow(
                [image_id] + [int(label in image_classes) for label in classes]
            )


def main():

    # Parse command-line arguments
    parser = argparse.ArgumentParser(
        description="Train a model with optional wandb logging"
    )
    parser.add_argument(
        "--use_wandb", type=bool, default=False, help="Enable wandb logging"
    )
    parser.add_argument(
        "--annotations-json",
        default=None,
        help="Optional backend annotation JSON containing records with id and type fields",
    )
 
    args = parser.parse_args()

    config_path = "config.yaml"
    cfg = open_config(config_path)

    annotation_tmpdir = None
    if args.annotations_json:
        annotation_tmpdir = tempfile.TemporaryDirectory()
        img_anns = os.path.join(annotation_tmpdir.name, "annotations.csv")
        annotations_json_to_csv(
            args.annotations_json,
            img_anns,
            cfg["global_classes"]["classes"],
        )
    else:
        img_anns = cfg["sample_classes"]["total_anns"]
        shared_csv = os.getenv("IMQ_ANNOTATIONS_CSV", "/project/3dlg-hcvc/bioscan_img_quality/annotations/total_anns.csv")
        if os.path.isfile(shared_csv):
            img_anns = shared_csv
            print(f"Using shared annotations: {img_anns}")

    # Define image directories
    # uncropped_dir = cfg["global_paths"]["bioscan_5m_imgs"]
    # cropped_dir = cfg["global_paths"]["cropped_bioscan_5m_imgs"]

    hdf5_path = cfg["global_paths"]["hdf5_path"]
    output_dir = cfg["global_paths"]["dst_dir"]
    training_results = cfg["global_paths"]["training_results"]

    # Define annotation directories
    train_anns_pth = cfg["global_paths"]["train_anns_pth"]
    val_anns_pth = cfg["global_paths"]["val_anns_pth"]
    test_anns_pth = cfg["global_paths"]["test_anns_pth"]

    # Define split ratios
    val_test_ratio = cfg["global_finetuning_settings"]["val_test_ratio"]
    test_ratio = cfg["global_finetuning_settings"]["test_ratio"]

    # Specify the batch size for the data loaders
    batch_size = cfg["global_finetuning_settings"]["batch_size"]
    n_epochs = cfg["global_finetuning_settings"]["n_epochs"]

    # Remove existing training results file if it exists
    if os.path.exists(training_results):
        os.remove(training_results)

    # get data splits
    train_df, val_df, test_df, train_df_breakdown, val_df_breakdown, test_df_breakdown = get_global_split(
        val_test_ratio, test_ratio, img_anns, output_dir, seed=42
    )

    train_df, val_df, test_df = split_to_csv(
        train_df, val_df, test_df, train_anns_pth, val_anns_pth, test_anns_pth
    )

    # get the dataset
    print(f"Loading data from HDF5: {hdf5_path}")
    train_data, val_data = get_multilabel_datasets(
        train_anns_pth, val_anns_pth, hdf5_path=hdf5_path
    )

    # print("Loading data from filesystem")
    # train_data, val_data = get_multilabel_datasets(
    #     train_anns_pth, val_anns_pth, uncropped_dir, cropped_dir
    # )

    # Call the function to get the data loaders
    train_loader, val_loader = get_data_loaders(train_data, val_data, batch_size)

    # Train the model and get the loss history
    results = main_train_eval(
        train_loader, val_loader, n_epochs, use_wandb=args.use_wandb
    )

    write_training_results(training_results, train_df_breakdown, val_df_breakdown, test_df_breakdown, results)

    if annotation_tmpdir is not None:
        annotation_tmpdir.cleanup()

    # shutil.rmtree(output_dir)


if __name__ == "__main__":
    main()
