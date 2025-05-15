import os
import random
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

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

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

def filter_out_dataloader_imgs(data,classified_imgs):

    filtered_data = []
    for item in data:
        img,label,path = item
        img_name = os.path.basename(path)
        if img_name not in classified_imgs:
            filtered_data.append((img,label,path))
   
    return filtered_data



def save_classified_imgs(input_batch, predicted_labels, target_labels, path):
    classified_dir = "correctly_classified_imgs"
    os.makedirs(classified_dir, exist_ok=True)

    # Convert tensor to PIL image
    transform = T.ToPILImage()

    # Ensure tensors are on CPU and detached from the graph
    predicted_labels = predicted_labels.clone().detach().cpu()
    target_labels = target_labels.clone().detach().cpu()

    
    # Determine which images were misclassified
    correct_classified_zeros = ((predicted_labels.squeeze() == target_labels.squeeze()) & (target_labels.squeeze() == 0))
    classified_indices = correct_classified_zeros.cpu().numpy().astype(bool)


    classified_indices = np.where(classified_indices)[0]  # Get indices


    for i in classified_indices:
        classified_image = transform(
            input_batch[i].cpu().clamp(0, 1).squeeze(0)  # Remove the batch dimension
        )

        img_name = str(os.path.basename(path[i]))
        save_path = os.path.join(classified_dir, img_name)
        # print(img_name)

        # Save the image
        classified_image.save(save_path)
    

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

    





  
