<div style="width: 1000px; font-size: 18px;"

#
# BIOSCAN - IMAGE FILTER
Reliable data is crucial for effective machine learning in the BIOSCAN project. In previous BIOSCAN iterations, image quality has not been used to filter out invalid images. The image filtering tool utilizes a CNN trained on all three categories within the BIOSCAN dataset. This enables streamlined classifications to identify, assess, and categorize valid and invalid images. By integrating these processes, the tool improves data collection and ensures that Bioscan experiments are conducted with high-quality, well-labeled datasets.

# Overview 
![Overview](./readme_images/invalid_valid_imgs.jpg)

The BIOSCAN Image Filtering tool, explores pipelined, binary, and multi-class classification methods, enhancing insect dataset quality by identifying, categorizing, and separating valid and invalid insect images as well as further distinguishing between invalid subcategories. 

Invalid images are divided into three subcategories: Empty - images with no detected insect,  Fragmented - images where most of the insect is cut off or only a small part is visible, and Blurry - images that are unclear or lack sharpness. Valid images are those that do not fall into any of the invalid categories, featuring a clearly visible, whole, or nearly whole insect within a defined boundary.

The ResNet-18 CNN is used for object,blur,and fragmentation detection. It's proven robustness guarantees precise classification of an object's presence, blurriness, and fragmentation to filter for high-quality images.
<br><br>


# Dataset
The images are from the "failed crop dataset" subset from BIOSCAN-1M, focusing on images that failed initial cropping attempts. This enables the filtering tool to tackle the most challenging instances where the current image filtering pipeline may struggle, whether due to genuine quality issues or processing failures. Some images may be easily identifiable while others may be of poor quality. Utilizing this dataset aims to improve the overall performance of our image filtering system, ensuring precise image categorization and filtering across diverse image types and conditions. 

## i) Annotations 
The dataset has been annotated to include bounding boxes identifying objects. Every image containing any object, regardless of its quality, size, or type, is annotated with a bounding box. Only completely empty dish images are not annotated with a bounding box. 

<!-- 
## ii) Good vs Bad image distinction

**Good** images are classified as having **all** of the following characteristics:
- Bounded object (image with a valid bounding box)
- Clear resolution 
- Whole/not fragmented -->

<!-- ![Good Images](./readme_images/valid_imgs.png)

**Bad** images are classifed as having **any** of the following characteristics:
- Unbounded objects (image without a bounded object) 
- Blurry resolution
- Fragmented (ie: majority of the image is cut off, only a wing/leg depicted, etc)

![Bad Images](./readme_images/invalid_imgs.png)  -->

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
To enhance the size and diversity of the training dataset, images were augmented to simulate blurriness and fragmentation, helping to balance the class distribution. Additionally, all images underwent random flipping and rotation transformations to improve the model's robustness to variations in orientation and appearance.




<br>

# The Model
![Classification methods](./readme_images/classification_methods.jpg)


The ResNet-18 CNN, pretrained on the ImageNet dataset was used for binary classification. ResNet-18 is less computationally intensive and faster to train compared to deeper versions, making it a suitable choice for binary classification tasks, which typically do not require extremely deep networks. 

<!-- ## i) Performance 
The model demonstrates robust performance, achieving high accuracy and F1 scores (approximately 90% each) with correspondingly low losses for both the training and validation splits, indicating effective learning and reliable real-world performance. -->


<br>


# Implement Tool

## 1. Setup Environment 
### Download [Anaconda](https://www.anaconda.com/download) onto your computer 
```shell
conda create -n Bioscan-ImgFilter python=3.10
conda activate Bioscan-ImgFilter
pip install -r requirements.txt 
```
## 2. Download dataset
```shell
pip install huggingface_hub
huggingface-cli download bioscan-img-filter/img-filter-dataset --repo-type dataset --include "dataset/*" --local-dir .
```

## 3. Download checkpoints
Download checkpoints for multiclass and binary classification.

```shell
pip install huggingface_hub
huggingface-cli download bioscan-img-filter/ckpt --repo-type dataset --include "checkpoints/*" --local-dir .
```

## 4. Filter images
Upon pasting the path to your input images, the categorized output will be stored in *classified_output*
```shell
python scripts/filter_imgs.py --input ~/path/to/input/images --output classified_output
```
## 5. Additional Details: understanding performance
### Train and evaluate the model

#### Training with wandb ENABLED

  - **5.1) Activate wandb**<br>
  **Register/Login** for a [free wandb account](https://wandb.ai/site)<br>
  *This enables tracking of training and evaluation metrics over time.*
    ```shell
    wandb login
    # Paste your wandb API key
    ```

    *Multiclass model training:*
    ```
    python scripts/multiclass.py --use_wandb True
    ```
    *Binary model training:*
    ```
    python scripts/binary.py --use_wandb True 
    ```

    *Pipelined model training:*
    ```
    python scripts/pipelined.py --use_wandb True 
    ```

#### Training with wandb DISABLED
*Exclude the wandb tag, for example:*
```
python scripts/multiclass.py
```


<!--
## 4. To view the model's inference
An image randomly chosen from the validation set is classified as either 'good' or 'bad' based on the model's prediction. The resulting classification and corresponding image are displayed, offering visual confirmation of the model's accuracy.
```
python scripts/inference.py 
```
--> 


</div>
