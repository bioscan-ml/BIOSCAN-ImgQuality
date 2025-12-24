import os
import random
import torch
import torchvision.models as models
from torchvision.models import ResNet18_Weights
import torchvision.transforms as T
import torch.nn as nn
import numpy as np
import yaml
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    multilabel_confusion_matrix,
)


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def open_config(config_path):
    with open(config_path, "r") as file:
        cfg = yaml.safe_load(file)
    return cfg


def write_training_results(output_file, train_df_breakdown, val_df_breakdown, test_df_breakdown, results):
    # Open the file in append mode to add content without overwriting
    with open(output_file, "a") as f:
        # Write the formatted output to the file
        f.write(
            f"\nTrain image breakdown: {train_df_breakdown} "
            f"\nVal image breakdown: {val_df_breakdown} "
            f"\nTest image breakdown: {test_df_breakdown}\n "
            f"\nBest Epoch: {results['best_epoch']} "
            f"\nBest Val Loss: {results['best_val_loss']} "
            f"\nBest Classification Report:\n\n{results['val_class_report']} "
            f"\nBest Confusion Matrix:\n{results['val_conf_matrix']}\n\n"
            # f"\nBest Correctly Classified:\n{results['best_correctly_classified_imgs']}\n\n"
        )


def assign_labels(
    img_pth_pred_true, pred_label, true_labels, pred_labels, cls_label_map
):
    for r in img_pth_pred_true:
        true_labels.append(r["true"])
        pred_labels.append(r["pred"])
    return true_labels, pred_labels


def compute_metrics(all_val_targets, all_val_predictions, classes, target_cls = None, mode="multilabel"):

    labels = list(range(len(classes)))

    if mode == "multilabel":
        conf_matrix = multilabel_confusion_matrix(all_val_targets, all_val_predictions)
        class_report = classification_report(all_val_targets, all_val_predictions, target_names=classes)

    elif mode == "multiclass":
        conf_matrix = confusion_matrix(all_val_targets, all_val_predictions, labels = labels)
        class_report = classification_report(all_val_targets, all_val_predictions, labels=labels, target_names=classes)
    
    elif mode == "binary":
        conf_matrix = confusion_matrix(all_val_targets, all_val_predictions)
        class_report = classification_report(all_val_targets, all_val_predictions, labels = labels, target_names=["other",target_cls])

    return conf_matrix, class_report


# Initialize a ResNet18 model with a custom final layer.
def initialize_binary_model(dropout):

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
    model.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(num_filters, 1))

    # Move model to device
    model = model.to(device)

    return model, device


# Initialize a ResNet18 model with a custom final layer.
def initialize_multi_class_label_model(dropout, n_classes):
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
    model.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(num_filters, n_classes))

    # Move model to device
    model = model.to(device)

    return model, device


def initialize_shared_dual_stream_model(dropout, num_classes):
    from bioscan_imgquality.models.shared_multilabel_model import SharedDualResNet
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SharedDualResNet(num_classes=num_classes, dropout=dropout).to(device)
    return model, device

def initialize_dual_stream_model(dropout, num_classes):
    from bioscan_imgquality.models.shared_multilabel_model import DualStreamModel
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DualStreamModel(num_classes, dropout).to(device)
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


def filter_out_dataloader_imgs(data, classified_imgs):

    filtered_data = []
    for item in data:
        img, label, path = item
        img_name = os.path.basename(path)
        if img_name not in classified_imgs:
            filtered_data.append((img, label, path))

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
    correct_classified_zeros = (
        predicted_labels.squeeze() == target_labels.squeeze()
    ) & (target_labels.squeeze() == 0)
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
    misclassified_indices = (
        (predicted_labels.squeeze() != target_labels.squeeze())
        .cpu()
        .numpy()
        .astype(bool)
    )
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
