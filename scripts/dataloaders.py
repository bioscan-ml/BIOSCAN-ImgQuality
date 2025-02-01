# import torch
# from torchvision import datasets, transforms


# def get_datasets(train_dir, val_dir):
#     # Define the transformations
#     train_transforms = transforms.Compose(
#         [   
#             # augment the training data
#             transforms.RandomHorizontalFlip(),
#             transforms.RandomRotation(30),
#             transforms.Resize((224, 224)),
#             transforms.ToTensor(),
#             transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
#         ]
#     )

#     val_transforms = transforms.Compose(
#         [
#             transforms.Resize((224, 224)),
#             transforms.ToTensor(),
#             transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
#         ]
#     )

#     # Create datasets
#     train_data = datasets.ImageFolder(train_dir, transform=train_transforms)
#     val_data = datasets.ImageFolder(val_dir, transform=val_transforms)

#     return train_data, val_data


# def get_data_loaders(train_data, val_data, batch_size):
#     # Create data loaders
#     train_loader = torch.utils.data.DataLoader(
#         train_data, shuffle=True, batch_size=batch_size
#     )
#     val_loader = torch.utils.data.DataLoader(
#         val_data, shuffle=True, batch_size=batch_size
#     )

#     return train_loader, val_loader



# # Define the directories containing the data
# train_dir = "./dataset/data_splits/train"
# val_dir = "./dataset/data_splits/val"

# # Get datasets
# train_data, val_data = get_datasets(train_dir, val_dir)

# train_loader, val_loader = get_data_loaders(train_data, val_data,10)
# for inputs, labels in train_loader:
#     print("Labels in this batch:", labels)
#     assert labels.min() >= 0 and labels.max() < 4, "Label out of range!"
#     break  # Print just the first batch


import torch
from torchvision import datasets, transforms
from PIL import Image
import os

class ImageFolderWithPaths(datasets.ImageFolder):
    """Custom dataset that returns image paths along with the images and labels."""
    
    def __getitem__(self, index):
        # Get the original path of the image
        path, label = super().__getitem__(index)
        return path, label

def get_datasets(train_dir, val_dir):
    # Define the transformations
    train_transforms = transforms.Compose(
        [
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(30),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    val_transforms = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    # Create datasets
    train_data = ImageFolderWithPaths(train_dir, transform=train_transforms)
    val_data = ImageFolderWithPaths(val_dir, transform=val_transforms)

    return train_data, val_data


def get_data_loaders(train_data, val_data, batch_size):
    # Create data loaders
    train_loader = torch.utils.data.DataLoader(
        train_data, shuffle=True, batch_size=batch_size
    )
    val_loader = torch.utils.data.DataLoader(
        val_data, shuffle=False, batch_size=batch_size
    )

    return train_loader, val_loader


# Define the directories containing the data
train_dir = "./dataset/data_splits/train"
val_dir = "./dataset/data_splits/val"

# Get datasets
train_data, val_data = get_datasets(train_dir, val_dir)

# Create data loaders
# train_loader, val_loader = get_data_loaders(train_data, val_data, batch_size=len(os.listdir(os.path.join(val_dir,"fragmented_imgs"))))

# Example usage
# for inputs, labels in train_loader:
    # # `inputs` will now contain the transformed tensors, while `labels` will contain the corresponding labels
    # print("Labels in this batch:", labels)
    # # Get the paths as well (for example, for saving images or debugging)
    # image_paths = [train_data.imgs[i][0] for i in range(len(labels))]
    # print("Image paths in this batch:", image_paths)
    # assert labels.min() >= 0 and labels.max() < 4, "Label out of range!"
    # break  # Print just the first batch




# for inputs, labels in val_loader:
#     print("Labels in this batch:", labels)
#     # image_paths = [train_data.imgs[i][] for i in range(len(labels))]
#     count = 0
#     for i in range(len(inputs)):
#         print(val_data.imgs[i][0])
#         count += 1
#     print(count)
#     # print("Image paths in this batch:", image_paths)

#     assert labels.min() >= 0 and labels.max() < 4, "Label out of range!"
#     break  # Print just the first batch

