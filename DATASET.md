# Data Structure in HDF5 Format
The BIOSCAN-5M data is stored in HDF5 format with the following structure.

## Group Structure
Each group represents a data split organized as follows:
- `train`: contains all data that are used for training.
- `val`: contains all data that are used in validation.
- `test`: contains all data that are used for testing.

## Dataset Structure
Each group contains several datasets:
- `processid`: stores the unique processs IDs for each sample.
- `original_images`: stores the uncropped original image data as byte arrays.
- `original_images_mask`: stores the length of each uncropped original image byte array.
- `cropped_images`: stores the cropped image data as byte arrays.
- `cropped_images_mask`: stores the length of each cropped image byte array.

The following datasets are binary labels with unlabeled (-1) support for each sample:
- `empty`: store empty annotations
- `blurry`: stores blur quality annotations
- `frag`: stores fragmentation annotations
- `valid`: stores image validity annotations
- `larvae`: stores whether the images shows a larval specimen
- `overexposed`: stores exposure quality annotations
- `multi_insect`: stores presence of multiple insects
- `bad_colour_balance`: stores color balance quality annotations

## Dataset Iterations
A new HDF5 file is created for each iteration of annotations.
- `BIOSCAN_5M_v0`: current version with 6767 annotations and 13 class labels

We stored images by converting the images into byte-encoded data with padding and record the lengths of each encoded image. This allows us to store the images in an HDF5 file. The encoded images are stored in the `original_images` or `cropped_images` datasets, while the lengths of the images are recorded in `original_images_mask` or `cropped_images_mask` respectively. To read them, you can reference:
```shell
original_image_enc_padded = hdf5_split_group["original_images"][idx].astype(np.uint8)
enc_length = hdf5_split_group["original_images_mask"][idx]
original_image_enc = original_image_enc_padded[:enc_length]
curr_image = Image.open(io.BytesIO(original_image_enc))
```
