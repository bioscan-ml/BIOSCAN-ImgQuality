<div style="width: 1000px; font-size: 18px;"

#
# BIOSCAN - IMAGE FILTER
Reliable data is crucial for effective machine learning in the BIOSCAN project. In previous BIOSCAN iterations, image quality has not been used to filter out invalid images. The image filtering tool utilizes a CNN trained on all three categories within the BIOSCAN dataset. This enables streamlined classifications to identify, assess, and categorize valid and invalid images. By integrating these processes, the tool improves data collection and ensures that Bioscan experiments are conducted with high-quality, well-labeled datasets.

# Overview 
![Overview](./readme_images/invalid_valid_imgs.jpg)

The BIOSCAN Image Filtering tool, explores pipelined, binary, and multi-class classification methods, enhancing insect dataset quality by identifying, categorizing, and separating valid and invalid insect images as well as further distinguishing between invalid subcategories. 

Invalid images are divided into 9 subcategories: 
- Empty: images with no detected insect
- Body part: images that contain only a fragment of an insect  
- Fragmented: images where most of the insect is cut off or only a small part is visible
- Multi-insect: images where multiple insects are present
- Blurry: images that are unclear or lack sharpness
- Overexposed: images that are overexposed (e.g. too bright)
- Bad colour balance: images with color balance issues
- Bad lighting: images with poor lighting (e.g. too dark)
- Corrupted: images with corrupt data

Acceptable images are divided into 4 subcategories: Larvae- images of larvae, Plant- images of plants, Crop fail- images that have been cropped incorrectly, and Valid- images are those that do not fall into any of the invalid categories, featuring a clearly visible, complete (or nearly complete) insect within a defined boundary.

The ResNet-18 CNN is used for object,blur,and fragmentation detection. It's proven robustness guarantees precise classification of an object's presence, blurriness, and fragmentation to filter for high-quality images.
<br><br>


# Dataset
The images are from the "failed crop dataset" subset from BIOSCAN-1M, focusing on images that failed initial cropping attempts. This enables the filtering tool to tackle the most challenging instances where the current image filtering pipeline may struggle, whether due to genuine quality issues or processing failures. Some images may be easily identifiable while others may be of poor quality. Utilizing this dataset aims to improve the overall performance of our image filtering system, ensuring precise image categorization and filtering across diverse image types and conditions. 

## i) Annotations 
The dataset has been annotated to include bounding boxes identifying objects. Every image containing any object, regardless of its quality, size, or type, is annotated with a bounding box. Only completely empty dish images are not annotated with a bounding box. 


## ii) Data Preprocessing Pipeline
![Failed crop subset](./readme_images/classical_pipeline.jpg)

The dataset was created using a semi-automated process consisting of three stages.Firstly the segmentation of the insect in each image is manually annotated, from which we obtain the bounding box. The annotated ground-truth bounding box is then used with a classical data pipeline to label the images as empty, blurry, fragmented, or valid.  Finally , we manually check and correct  the labels to ensure accurate classification into these categories. 

**1) Cropping - bounding box evaluation:**

- No Bounding Box: Classified as "invalid - empty" (no insect).
- Bounding Box Present: Cropped to the bounding box to focus on the insect.

**2) Resolution evaluation:**

- Blurry Images: Classified as "invalid - blurry".
- Clear Images: Mapped to their respective uncropped image versions for the next step.

**3) Fragmentation evaluation:** <br>
Note: Fragmentation detection classifies an insect as fragmented if only a small fragmented of the insect appears or it is almost entirely cut-off. Therefore, the uncropped, original versions of the previously cropped clear images are needed for this evaluation.

- Fragmented/Cut-off Insects: Classified as "invalid - fragmented".
- Whole/Mostly Visible Insects: Classified as "good".

**3) Valid evaluation:** <br>

- Images are placed into their respective invalid categories. If the image passes all three evaluations, it is deemed valid. 

## iii) Data Augmentation
![Failed crop subset](./readme_images/example_augmentations.jpg)

To enhance the size and diversity of the training dataset, images were augmented to simulate blurriness and fragmentation, helping to balance the class distribution. Additionally, all images underwent random flipping and rotation transformations to improve the model's robustness to variations in orientation and appearance.
<br>

# The Model
![Classification methods](./readme_images/classification_methods.jpg)

All methods use the ResNet-18 CNN for classification. ResNet-18 is less computationally intensive and faster to train compared to deeper versions, making it a suitable choice for classification tasks, which typically do not require extremely deep networks. 

The pipelined approach performs a series of binary classifications to sequentially filter out invalid images. The non-pipelined Binary approach independently performs binary classifications, classifying an invalid class out of all other images. The Multi-class approach classifies all images categories in parallel. THe muliclass approach was implemented for the filtering tool due to having the best performance. 

<br>


# Implement Tool

## 1. Setup Environment 
### Download [Anaconda](https://www.anaconda.com/download) onto your computer 
```shell
conda env create -f environment.yml -n bioscan_imgquality
conda activate bioscan_imgquality
```
## 2. Download data
```shell

# Download dataset
huggingface-cli download bioscan-ml/imgquality --repo-type dataset --include "dataset/*" --local-dir .
```
The data is stored in HDF5 format - see the [file documentation](DATASET.md) for more information.


## 3. Get image quality
Get model predictions for a set of input images stored in HDF5 format.

The input images must be stored in a flat HDF5 format with at least the following datasets:
- `processid`: stores the unique processs IDs for each sample.
- `original_images`: stores the uncropped original image data as byte arrays.
- `original_images_mask`: stores the length of each uncropped original image byte array.
- `cropped_images`: stores the cropped image data as byte arrays.
- `cropped_images_mask`: stores the length of each cropped image byte array.

See the [file documentation](DATASET.md) for more information.

Upon pasting the path to your input file, the categorized output (image_probabilities.csv) will be stored in *classified_output*
```shell
python -m scripts.get_img_quality --hdf5 /path/to/hdf5/input --output classified_output
```
Optionally, get predictions for a particular Img-Quality split (train, val, or test):
```shell
python -m scripts.get_img_quality --hdf5 /path/to/hdf5/input --split split --output classified_output
```

# Model training

**Activate wandb**<br>
Register/Login for a [free wandb account](https://wandb.ai/site)<br>
*This enables tracking of training and evaluation metrics over time.*
  ```shell
  wandb login
  # Paste your wandb API key
  ```

**Multilabel model training:**
  ```
  # wandb enabled
  python -m scripts.multilabel --use_wandb True
  # wandb disabled
  python -m scripts.multilabel
  ```

## Evaluation

Evaluate a model on a test set and compare performance with a previously trained model.

Upon pasting the path to a previous model's checkpoint and the test set to score, the evaluation results will be printed with:
```shell
python -m scripts.test_evaluation --prev_checkpoint /path/to/previous/model/checkpoint --test_set /path/to/test/set
```

This assumes the current model's checkpoint is saved as checkpoints/best_multilabel_checkpoint.pth.

## Zero-shot CLIP audit

The repository also includes a zero-shot CLIP script for quickly auditing
concepts such as plants and empty images. It uses competing positive/negative
prompts and averages several prompt templates. Install OpenAI's CLIP package
inside the environment first:

```shell
pip install git+https://github.com/openai/CLIP.git
```

Run it on an HDF5 split:

```shell
python -m scripts.clip_zero_shot \
  --hdf5 dataset/cropped_uncropped_6k_images.hdf5 \
  --split test \
  --output classified_output/clip_predictions.csv
```

Add a custom binary task as `NAME=POSITIVE|NEGATIVE`, or replace the default
prompt templates with your own:

```shell
python -m scripts.clip_zero_shot \
  --hdf5 dataset/cropped_uncropped_6k_images.hdf5 \
  --task insect="an image of an insect|an image with no insect" \
  --template "a clear photo of {}" \
  --template "a specimen photograph of {}"
```

</div>
