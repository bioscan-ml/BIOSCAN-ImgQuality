import h5py
import io
import numpy as np
from PIL import Image
import pandas as pd

def append_data(data_list, entry):
    data_list["pid"].append(entry["pid"])
    data_list["cropped_images"].append(entry["img"])
    data_list["cropped_images_mask"].append(entry["mask"])
    data_list["blurry"].append(entry["blurry"])
    data_list["frag"].append(entry["frag"])
    data_list["larvae"].append(entry["larvae"])
    data_list["overexposed"].append(entry["overexposed"])
    data_list["multi_insect"].append(entry["multi_insect"])
    data_list["bad_colour_balance"].append(entry["bad_colour_balance"])

def write_group(group, data):
    group.create_dataset("processsid", data=np.array(data["pid"], dtype="S", compression="gzip"))
    group.create_dataset("cropped_images", data=np.array(data["cropped_images"], dtype="S", compression="gzip"))
    group.create_dataset("cropped_images_mask", data=np.array(data["cropped_images_mask"], dtype="S", compression="gzip"))
    group.create_dataset("blurry", data=np.array(data["blurry"], dtype=np.int8, compression="gzip"))
    group.create_dataset("frag", data=np.array(data["frag"], dtype=np.int8, compression="gzip"))
    group.create_dataset("larvae", data=np.array(data["larvae"], dtype=np.int8, compression="gzip"))
    group.create_dataset("overexposed", data=np.array(data["overexposed"], dtype=np.int8, compression="gzip"))
    group.create_dataset("multi_insect", data=np.array(data["multi_insect"], dtype=np.int8, compression="gzip"))
    group.create_dataset("bad_colour_balance", data=np.array(data["bad_colour_balance"], dtype=np.int8, compression="gzip"))


def create_hdf5_file(existing_hdf5_path, output_path):

    df = pd.read_csv("dataset/data_splits/annotations_with_splits.csv")
    df = df.set_index("id")

    with h5py.File(output_path, 'w', libver="latest") as hdf5_file:
        train_group = hdf5_file.create_group('train')
        val_group = hdf5_file.create_group('val')
        test_group = hdf5_file.create_group('test')
        unassigned_group = hdf5_file.create_group('unassigned')

        # initialize data lists
        train_data = {"pid": [], "original_images": [], "original_images_mask": [], "cropped_images": [], "cropped_images_mask": [], "blurry": [], "frag": [], "valid": [], "larvae": [], "overexposed": [], "multi_insect": [], "bad_colour_balance": []}
        val_data = {"pid": [], "original_images": [], "original_images_mask": [], "cropped_images": [], "cropped_images_mask": [], "blurry": [], "frag": [], "valid": [], "larvae": [], "overexposed": [], "multi_insect": [], "bad_colour_balance": []}
        test_data = {"pid": [], "original_images": [], "original_images_mask": [], "cropped_images": [], "cropped_images_mask": [], "blurry": [], "frag": [], "valid": [], "larvae": [], "overexposed": [], "multi_insect": [], "bad_colour_balance": []}
        unassigned_data = {"pid": [], "original_images": [], "original_images_mask": [], "cropped_images": [], "cropped_images_mask": [], "blurry": [], "frag": [], "valid": [], "larvae": [], "overexposed": [], "multi_insect": [], "bad_colour_balance": []}

        print("Getting the cropped image data...")
        # get the cropped image data from the existing hdf5
        with h5py.File(existing_hdf5_path, "r", libver="latest") as src:
            group = src['all_keys'] # temp read from one group only 

            # arrays for processid, original_images, original_images_mask, cropped_images, cropped_images_mask
            for i in range(len(group["processid"])):
                print("Searching processid in splits csv...")
                pid = group["processid"][i].decode("utf-8")
                
                # refactor later
                if pid in df.index:
                    row = df.loc[pid]
                    split = row["split"]

                    blurry = row["blurry"]
                    frag = row["frag"]
                    valid = row["valid"]
                    larvae = row["larvae"]
                    overexposed = row["overexposed"]
                    multi_insect = row["multi_insect"]
                    bad_colour_balance = row["bad_colour_balance"]
                else:
                    split = "unassigned"

                    # use -1 for unlabeled data (not yet annotated)
                    blurry = -1
                    frag = -1
                    valid = -1
                    larvae = -1
                    overexposed = -1
                    multi_insect = -1
                    bad_colour_balance = -1

                cropped_images = group["image"][i]
                cropped_images_mask = group["image_mask"][i]

                entry = {
                    "pid": pid,
                    "img": cropped_images,
                    "mask": cropped_images_mask,
                    "blurry": blurry,
                    "frag": frag,
                    "valid": valid,
                    "larvae": larvae,
                    "overexposed": overexposed,
                    "multi_insect": multi_insect,
                    "bad_colour_balance": bad_colour_balance
                }

                print("Appending the data...")
                if split == "train":
                    append_data(train_data, entry)
                elif split == "val":
                    append_data(val_data, entry)
                elif split == "test":
                    append_data(test_data, entry)
                else:
                    append_data(unassigned_data, entry)
            
            print("Writing the data...")
            write_group(train_group, train_data)
            write_group(val_group, val_data)
            write_group(test_group, test_data)
            write_group(unassigned_group, unassigned_data)

        
        # get the original image data using solr


if __name__ == "__main__":
    # setup
    existing_hdf5_path = "/project/3dlg-hcvc/bioscan/www/BIOSCAN_CLIP_for_downloading/BIOSCAN_5M.hdf5"
    output_path = "/project/3dlg-hcvc/bioscan_img_quality/www/BIOSCAN_5M.hdf5"
    temp_path = "dataset/BIOSCAN_5M.hdf5" # used for testing
    
    print("Creating the HDF5 file...")

    create_hdf5_file(existing_hdf5_path, temp_path)

    print("BIOSCAN_5M.hdf5 saved in /dataset.")
