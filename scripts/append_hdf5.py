import h5py
import numpy as np
import pandas as pd

def append_data(data_list, entry):
    data_list["pid"].append(entry["pid"])
    data_list["cropped_images"].append(entry["img"])
    data_list["cropped_images_mask"].append(entry["mask"])
    data_list["empty"].append(entry["empty"])
    data_list["blurry"].append(entry["blurry"])
    data_list["frag"].append(entry["frag"])
    data_list["valid"].append(entry["valid"])
    data_list["larvae"].append(entry["larvae"])
    data_list["overexposed"].append(entry["overexposed"])
    data_list["multi_insect"].append(entry["multi_insect"])
    data_list["bad_colour_balance"].append(entry["bad_colour_balance"])

def append_dataset(group, dataset_name, new_data):
    dataset = group[dataset_name]

    current_size = dataset.shape[0]
    new_size = current_size + len(new_data)

    dataset.resize((new_size,) + dataset.shape[1:])

    dataset[current_size:new_size] = new_data

def append_group(group, data):
    if len(data["pid"]) == 0:
        return

    append_dataset(group, "processid", np.array(data["pid"], dtype="S"))
    append_dataset(group, "cropped_images", np.array(data["cropped_images"]))
    append_dataset(group, "cropped_images_mask", np.array(data["cropped_images_mask"]))
    
    append_dataset(group, "empty", np.array(data["empty"], dtype=np.int8))
    append_dataset(group, "blurry", np.array(data["blurry"], dtype=np.int8))
    append_dataset(group, "frag", np.array(data["frag"], dtype=np.int8))
    append_dataset(group, "valid", np.array(data["valid"], dtype=np.int8))
    append_dataset(group, "larvae", np.array(data["larvae"], dtype=np.int8))
    append_dataset(group, "overexposed", np.array(data["overexposed"], dtype=np.int8))
    append_dataset(group, "multi_insect", np.array(data["multi_insect"], dtype=np.int8))
    append_dataset(group, "bad_colour_balance", np.array(data["bad_colour_balance"], dtype=np.int8))

def create_empty_data():
    return {
        "pid": [],
        "original_images": [],
        "original_images_mask": [],
        "cropped_images": [],
        "cropped_images_mask": [],
        "empty": [],
        "blurry": [],
        "frag": [],
        "valid": [],
        "larvae": [],
        "overexposed": [],
        "multi_insect": [],
        "bad_colour_balance": []
    }

def append_to_hdf5(existing_hdf5_path, output_path, source_group_name):
    df = pd.read_csv("dataset/data_splits/annotations_with_splits.csv")
    df = df.set_index("id")

    annotation_map = df.to_dict("index")

    train_data = create_empty_data()
    val_data = create_empty_data()
    test_data = create_empty_data()
    unassigned_data = create_empty_data()

    with h5py.File(existing_hdf5_path, "r", libver="latest") as src:
        group = src[source_group_name]

        processids = group["processid"].asstr()

        print(f"Processing group: {source_group_name}")
        for i in range(len(processids)):
            pid = processids[i]
            row = annotation_map.get(pid)

            if row is not None:
                split = row["split"]

                empty = row["empty"]
                blurry = row["blurry"]
                frag = row["frag"]
                valid = row["valid"]
                larvae = row["larvae"]
                overexposed = row["overexposed"]
                multi_insect = row["multi_insect"]
                bad_colour_balance = row["bad_colour_balance"]
            else:
                split = "unassigned"

                empty = -1
                blurry = -1
                frag = -1
                valid = -1
                larvae = -1
                overexposed = -1
                multi_insect = -1
                bad_colour_balance = -1
            
            entry = {
                "pid": pid,
                "img": group["image"][i],
                "mask": group["image_mask"][i],
                "empty": empty,
                "blurry": blurry,
                "frag": frag,
                "valid": valid,
                "larvae": larvae,
                "overexposed": overexposed,
                "multi_insect": multi_insect,
                "bad_colour_balance": bad_colour_balance
            }

            if split == "train":
                append_data(train_data, entry)
            elif split == "val":
                append_data(val_data, entry)
            elif split == "test":
                append_data(test_data, entry)
            else:
                append_data(unassigned_data, entry)

    print("Appending data to HDF5 file...")

    with h5py.File(output_path, "a", libver="latest") as out_file:
        append_group(out_file["train"], train_data)
        append_group(out_file["val"], val_data)
        append_group(out_file["test"], test_data)
        append_group(out_file["unassigned"], unassigned_data)

    print("Finished appending.")

if __name__ == "__main__":
    # setup
    existing_hdf5_path = "/project/3dlg-hcvc/bioscan/www/BIOSCAN_CLIP_for_downloading/BIOSCAN_5M.hdf5"
    output_path = "/project/3dlg-hcvc/bioscan_img_quality/www/BIOSCAN_5M.hdf5"
    temp_path = "dataset/BIOSCAN_5M.hdf5" # used for testing

    # val_seen, val_unseen, other_heldout, no_split_and_seen_train, test_seen, test_unseen
    source_group_name = "no_split_and_seen_train"

    append_to_hdf5(existing_hdf5_path, output_path, source_group_name)