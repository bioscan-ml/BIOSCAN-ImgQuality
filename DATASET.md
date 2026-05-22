# Data Structure in HDF5 Format
The BIOSCAN-5M data is stored in HDF5 format with the following structure.

## Group Structure
Each group represents a data split organized as follows:
- `train`: contains all data that are used for training.
- `val`: contains all data that are used in validation.
- `test`: contains all data that are used for testing.
- `unassigned`: contains all data that have not yet been assigned to a split, i.e., data that we do not yet have annotations for.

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
