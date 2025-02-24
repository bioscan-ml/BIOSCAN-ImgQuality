import os
from torch.nn.modules.loss import BCEWithLogitsLoss
import torch
import torchvision.models as models
from torchvision.models import ResNet18_Weights
import torchvision.transforms as T
import sys
sys.path.append('data_processing/')
from utils.helper_functions import create_output_directories

import torch.nn as nn
from PIL import Image
import numpy as np 


# Training step for neural network
def train_step(model, optimizer, loss_fn, input_data, target_labels):

    # enter train mode
    model.train()

    # make prediction
    input_predictions = model(input_data)

    # compute loss
    loss = loss_fn(input_predictions, target_labels)

    loss.backward()
    optimizer.step()
    optimizer.zero_grad()

    return loss


# Initialize a ResNet18 model with a custom final layer.
def initialize_binary_model():

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = models.resnet18(weights=ResNet18_Weights.DEFAULT)

    # Freeze all parameters
    for param in model.parameters():
        param.requires_grad = False

    # Unfreeze last few layers
    for param in model.layer3.parameters():
        param.requires_grad = True

    # for param in model.layer3.parameters():
    #    param.requires_grad = True

    # Add a new final layer
    num_filters = model.fc.in_features
    # model.fc = nn.Linear(num_filters, 1)
    model.fc = nn.Sequential(nn.Dropout(0.4), nn.Linear(num_filters, 1))

    # Move model to device
    model = model.to(device)

    return model, device


# Initialize a ResNet18 model with a custom final layer.
def initialize_multiclass_model(n_classes):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = models.resnet18(weights=ResNet18_Weights.DEFAULT)

    # Freeze all parameters
    for param in model.parameters():
        param.requires_grad = False

    # Unfreeze last few layers
    for param in model.layer3.parameters():
        param.requires_grad = True

    # Add a new final layer
    num_filters = model.fc.in_features
    #model.fc = nn.Sequential(nn.Dropout(0.4), nn.Linear(num_filters, n_classes))
    model.fc = nn.Linear(num_filters, 4) 

    # Move model to device
    model = model.to(device)

    return model, device


# Get binary BCE loss function
def get_binary_loss_fn(class_weights=None):
    if class_weights is not None:
        class_weights = torch.tensor(class_weights).to(torch.device)
        return torch.nn.BCEWithLogitsLoss(pos_weight=class_weights)
    else:
        return torch.nn.BCEWithLogitsLoss()


# Get binary cross-entropy loss function.
def get_multiclass_loss_fn():
    return nn.CrossEntropyLoss()  # Correct for multiclass classification



def filter_out_class_1_imgs(input_batch, predicted_labels, target_labels):
    # misclassified_dir = "filtered_other_imgs"
    # os.makedirs(misclassified_dir, exist_ok=True)
    classified_valid = []

    # Ensure tensors are on CPU and detached from the graph
    predicted_labels = predicted_labels.clone().detach().cpu()
    target_labels = target_labels.clone().detach().cpu()

    # Array to store images with predicted label 0
    filtered_other_images = []

    for i in range(len(predicted_labels)):
        # Check if predicted label is zero
        if predicted_labels[i].item() == 1:
            # # Convert the input image tensor to a PIL image
            # image = input_batch[i].cpu().clamp(0, 1)  # Ensure values are in [0, 1]
            # misclassified_image = T.ToPILImage()(image)  # Convert to PIL image
            
            # Save the image or append to the list
            file_name = f"pred_other_idx_{i}.png"
            # save_path = os.path.join(misclassified_dir, file_name)
            # misclassified_image.save(save_path)
            
            # Optionally, you can store it in an array for further processing
            # filtered_other_images.append(misclassified_image)

    return filtered_other_images


# Example usage
# zero_images = misclassified_imgs(val_dir, predicted_labels, target_labels)


def misclassified_imgs(input_batch, predicted_labels, target_labels):
    misclassified_dir = "misclassified_imgs"
    os.makedirs(misclassified_dir, exist_ok=True)

    # Convert tensor to PIL image
    transform = T.ToPILImage()

    # Ensure tensors are on CPU and detached from the graph
    predicted_labels = predicted_labels.clone().detach().cpu()
    target_labels = target_labels.clone().detach().cpu()

    # Determine which images were misclassified
    misclassified_indices = (predicted_labels.squeeze() != target_labels.squeeze()).cpu().numpy().astype(bool)
    misclassified_indices = np.where(misclassified_indices)[0]  # Get indices

    for i in misclassified_indices:
        # Convert the misclassified tensor image to a PIL image
        misclassified_image = transform(
            input_batch[i].cpu().clamp(0, 1).squeeze(0)  # Remove the batch dimension
        )

        # Get the true and predicted labels
        true_label = int(target_labels[i].item())
        predicted_label = int(predicted_labels[i].item())
        file_name = f"idx_{i}_true_{true_label}_pred_{predicted_label}.png"
        save_path = os.path.join(misclassified_dir, file_name)

        # Save the image
        misclassified_image.save(save_path)


def add_class_1_imgs(class_1_imgs_arr, other_imgs):
    # Create a list to hold images that will be deleted
    class_1_basenames = []
    # check if array of classified class_1 images
    for img in class_1_imgs_arr:
        class_1_basenames .append(os.path.basename(img))

    # class_1_basenames = [os.path.basename(img) for img in class_1_imgs_arr]

    # Check for images in class_1_imgs_arr that are in other_imgs
    
    for img in other_imgs:
        basename = os.path.basename(img)  # Get the basename of the current other image
        # Check if the basename is in the class_1_basenames
        if basename in class_1_basenames:
            print("REMOVING IMAGE",img)
            other_imgs.add(img)
    
    return other_imgs  # return the modified list



  
