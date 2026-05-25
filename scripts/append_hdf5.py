import h5py
import numpy as np
import pandas as pd

CHUNK_SIZE = 512

def get_existing_pids(output_path):
    print("Getting exisiting pids in the hdf5...")
    existing_pids = set()

    with h5py.File(output_path , "r") as f:
        for split in ["train", "val", "test", "unassigned"]:
            pids = f[split]["processid"].asstr()[:]
            existing_pids.update(f[split]["processid"].asstr()[:])

    print("Finished.")

    return existing_pids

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

    for key in [
        "pid",
        "cropped_images",
        "cropped_images_mask",
        "empty",
        "blurry",
        "frag",
        "valid",
        "larvae",
        "overexposed",
        "multi_insect",
        "bad_colour_balance",
    ]:
        data[key].clear()


def create_empty_data():
    return {
        "pid": [],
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
    df = pd.read_csv(
        "dataset/data_splits/annotations_with_splits.csv",
        usecols=[
            "id",
            "split",
            "empty",
            "blurry",
            "frag",
            "valid",
            "larvae",
            "overexposed",
            "multi_insect",
            "bad_colour_balance",
        ],
        dtype={
            "id": str,
            "split": str,
            "empty": np.int8,
            "blurry": np.int8,
            "frag": np.int8,
            "valid": np.int8,
            "larvae": np.int8,
            "overexposed": np.int8,
            "multi_insect": np.int8,
            "bad_colour_balance": np.int8,
        },
    )
    df = df.set_index("id")

    train_data = create_empty_data()
    val_data = create_empty_data()
    test_data = create_empty_data()
    unassigned_data = create_empty_data()

    existing_pids = get_existing_pids(output_path)

    # read from existing hdf5, append to new 
    with h5py.File(existing_hdf5_path, "r", libver="latest") as src, \
         h5py.File(output_path, "a", libver="latest") as out_file:
        
        group = src[source_group_name]
        processids = group["processid"].asstr()

        print(f"Processing group: {source_group_name}")
        for i, pid in enumerate(processids):
            if pid in existing_pids:
                continue

            if pid in df.index:
                row = df.loc[pid]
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
                split = "unassigned" # don't have annotations for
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
                "bad_colour_balance": bad_colour_balance,
            }

            if split == "train":
                append_data(train_data, entry)
                if len(train_data["pid"]) >= CHUNK_SIZE:
                    append_group(out_file["train"], train_data)
            elif split == "val":
                append_data(val_data, entry)
                if len(val_data["pid"]) >= CHUNK_SIZE:
                    append_group(out_file["val"], val_data)
            elif split == "test":
                append_data(test_data, entry)
                if len(test_data["pid"]) >= CHUNK_SIZE:
                    append_group(out_file["test"], test_data)
            else:
                append_data(unassigned_data, entry)
                if len(unassigned_data["pid"]) >= CHUNK_SIZE:
                    append_group(out_file["unassigned"], unassigned_data)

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