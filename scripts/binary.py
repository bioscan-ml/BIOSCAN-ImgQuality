# import os
# import argparse
# import shutil
# from bioscan_imgquality.data_processing.annotate import (

#     write_multiclass_binary_anns_csv,
#     model_id_to_class_map,
# )
# from bioscan_imgquality.data_processing.data_splits import (
#     get_global_split,
#     split_to_csv,
# )
# from bioscan_imgquality.models.binary_main_train_eval import main_train_eval
# from bioscan_imgquality.models.train_helper_functions import (
#     open_config,
#     write_training_results,
# )
# from bioscan_imgquality.data_processing.dataloaders import (
#     get_data_loaders,
#     get_single_label_datasets,
# )


# def main():

#     # Parse command-line arguments
#     parser = argparse.ArgumentParser(
#         description="Train a model with optional wandb logging"
#     )
#     parser.add_argument(
#         "--use_wandb", type=bool, default=False, help="Enable wandb logging"
#     )
#     args = parser.parse_args()

#     config_path = "config.yaml"
#     cfg = open_config(config_path)

#     # Define the directories containing the data
#     input_dir = cfg["global_paths"]["bioscan_5m_imgs"]
#     output_dir = cfg["global_paths"]["dst_dir"]

#     # Define training results storage and finetuning details
#     training_results = cfg["global_paths"]["training_results"]
#     classes = cfg["global_classes"]["classes"]
#     batch_size = cfg["global_finetuning_settings"]["batch_size"]
#     n_epochs = cfg["global_finetuning_settings"]["n_epochs"]

#     # Define split ratios
#     train_ratio = cfg["global_finetuning_settings"]["train_ratio"]
#     val_ratio = cfg["global_finetuning_settings"]["val_ratio"]

#     # Define annotations
#     img_anns = cfg["binary"]["img_anns"]
#     train_anns_pth = cfg["global_paths"]["train_anns_pth"]
#     val_anns_pth = cfg["global_paths"]["val_anns_pth"]
#     test_anns_pth = cfg["global_paths"]["test_anns_pth"]

#     binary_anns_csv = cfg["failed_crop_subset"]["failed_crop_binary_anns"]
#     failed_crop_imgs_json_pth = cfg["failed_crop_subset"]["failed_crop_json"]

#     # Remove existing training results file if it exists
#     if os.path.exists(training_results):
#         os.remove(training_results)

#     for target_cls in classes:

#         id_to_class_map = model_id_to_class_map(
#             failed_crop_imgs_json_pth, multilabel_mode=False
#         )

#         # Get data annotations
#         annotations = binary_annotate_data(
#             input_dir, classes, id_to_class_map, target_cls
#         )

#         write_multiclass_binary_anns_csv(annotations, binary_anns_csv)

#         # Split data
#         train_df, val_df, test_df = get_global_split(
#             train_ratio, val_ratio, img_anns, output_dir, seed=42
#         )
#         train_df, val_df, test_df = split_to_csv(
#             train_df, val_df, test_df, train_anns_pth, val_anns_pth, test_anns_pth
#         )

#         # Get the datasets
#         train_data, val_data = get_single_label_datasets(
#             train_anns_pth, val_anns_pth, input_dir
#         )

#         # Get the data loaders
#         train_loader, val_loader = get_data_loaders(train_data, val_data, batch_size)

#         # Train the model and get the loss history
#         results = main_train_eval(
#             train_loader, val_loader, n_epochs, target_cls, mode="binary", use_wandb=args.use_wandb
#         )

#         with open(training_results, "a") as f:
#             # Write the formatted output to the file
#             f.write(
#                 f"********************************{target_cls} results**********************************************\n\n"
#             )
#         write_training_results(training_results, results)

#         # Delete the datasplit
#         shutil.rmtree(output_dir)

#     # Delete the target class vs others annotations
#     os.remove(img_anns)


# if __name__ == "__main__":
#     main()
