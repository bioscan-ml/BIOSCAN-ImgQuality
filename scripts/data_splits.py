# import os
# import shutil
# from sklearn.model_selection import train_test_split
# import sys

# sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'utils')))
# sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'data_processing')))
# from data_processing.data_splits import binary_split_data
# from utils.helper_functions import count_dir_imgs, delete_directory

# def main(): 
#     #Define the directories containing the data
#     filtered_dir= "dataset/filtered_imgs/"
#     valid_dir = "dataset/filtered_imgs/"
#     output_dir = "dataset/data_splits/"

#     categories = ["empty_imgs","blurry_imgs","fragmented_imgs","valid_imgs"]

#     for cat in categories:
#         target_category = cat
#         # Get paths for different data splits
#         (target_train_folder_path, target_val_folder_path, target_test_folder_path,
#                 other_imgs_train_folder_path, other_imgs_val_folder_path, other_imgs_test_folder_path) = binary_split_data(filtered_dir, output_dir, target_category)

#         # Count and print images in each directory
#         print(f"{cat} Train Images: {count_dir_imgs(target_train_folder_path)}")
#         print(f"{cat} Validation Images: {count_dir_imgs(target_val_folder_path)}")
#         print(f"{cat} Test Images: {count_dir_imgs(target_test_folder_path)}\n")

#         print(f"other_imgs Train Images: {count_dir_imgs(other_imgs_train_folder_path)}")
#         print(f"other_imgs Validation Images: {count_dir_imgs(other_imgs_val_folder_path)}")
#         print(f"other_imgs Test Images: {count_dir_imgs(other_imgs_test_folder_path)}\n")

#         print("---------------------------------------------------------------------------------")

#         delete_directory(os.path.join("dataset/","data_splits"))



# if __name__ == "__main__":
#     main()

