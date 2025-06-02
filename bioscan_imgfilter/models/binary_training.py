import os
import torch
import wandb
from tqdm import tqdm
from torch.optim.lr_scheduler import ReduceLROnPlateau
import yaml
from bioscan_imgfilter.models.training_helperFunctions import (
    initialize_binary_model,
    get_binary_loss_fn,
    save_classified_imgs,
    set_seed,
    train_step,
    misclassified_imgs,
)
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    accuracy_score,
)

config_path = "bioscan_imgfilter/data_processing/config.yaml"
with open(config_path, "r") as file:
    cfg = yaml.safe_load(file)

ckpt_path = cfg["binary"]["ckpt_path"]
os.makedirs("checkpoints", exist_ok=True)


def train_model(train_loader, val_loader, n_epochs, use_wandb=False):

    lr = cfg["global_finetuning_settings"]["learning_rate"]
    weight_decay = cfg["global_finetuning_settings"]["weight_decay"]
    patience = cfg["global_finetuning_settings"]["lr_scheduler_patience"]
    factor = cfg["global_finetuning_settings"]["lr_decay"]

    set_seed(seed=42)

    # Initialize the model,loss, optimizer,and training step function
    model, device = initialize_binary_model()
    loss_fn = get_binary_loss_fn()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = ReduceLROnPlateau(optimizer, "min", patience=patience, factor=factor)

    epoch_train_loss = []
    epoch_val_loss = []
    epoch_train_acc = []
    epoch_val_acc = []

    # Initialize variables for tracking the best model weights and loss
    best_model_wts = model.state_dict()
    best_loss = float("inf")

    if use_wandb:
        wandb.init(
            # track hyperparameters and run metadata
            config={"learning_rate": lr},
        )

    # Loop through each epoch
    for epoch in range(n_epochs):
        epoch_loss = 0
        all_train_targets = []
        all_train_predictions = []

        # Iterate through the training dataset
        for i, data in tqdm(enumerate(train_loader), total=len(train_loader)):
            input_batch, target_labels_batch, path = data
            input_batch = input_batch.to(device)
            target_labels_batch = target_labels_batch.unsqueeze(1).float().to(device)

            # Calculate loss and update model parameters
            loss = train_step(
                model, optimizer, loss_fn, input_batch, target_labels_batch
            )
            epoch_loss += loss.item() / len(train_loader)

            # Calculate training accuracy
            input_predictions = model(input_batch)

            # Calculating good/bad class
            predicted_labels = torch.sigmoid(input_predictions) > 0.5
            all_train_targets.extend(target_labels_batch.cpu().numpy())
            all_train_predictions.extend(predicted_labels.cpu().numpy())

            # if epoch == n_epochs - 1:
            #     classified_arr = save_classified_imgs(
            #         input_batch, predicted_labels, target_labels_batch, path
            #     )

        train_accuracy = accuracy_score(all_train_targets, all_train_predictions)
        train_f1_score = f1_score(all_train_targets, all_train_predictions)

        print(
            f"\nEpoch: {epoch+1}, Train Loss: {epoch_loss:.4f}, Train Accuracy: {train_accuracy*100:.4f}%, Train F1 Score: {train_f1_score:.4f}"
        )
        epoch_train_acc.append(train_accuracy * 100)
        epoch_train_loss.append(epoch_loss)

        # Set the model to evaluation mode
        model.eval()
        with torch.no_grad():
            total_val_loss = 0
            all_val_predictions = []
            all_val_targets = []

            # Iterate through the validation dataset
            for input_batch, target_labels_batch, path in val_loader:
                input_batch = input_batch.to(device)
                target_labels_batch = (
                    target_labels_batch.unsqueeze(1).float().to(device)
                )

                # Calculate validation loss
                input_predictions = model(input_batch)
                val_loss = loss_fn(input_predictions, target_labels_batch)
                total_val_loss += val_loss.item() / len(val_loader)

                # Calculate vallidation F1 Score
                predicted_labels = torch.sigmoid(input_predictions) > 0.5
                all_val_targets.extend(target_labels_batch.cpu().numpy())
                all_val_predictions.extend(predicted_labels.cpu().numpy())

                # Save misclassified images during the last epoch
                if epoch == n_epochs - 1:
                    misclassified_imgs(
                        input_batch, predicted_labels, target_labels_batch
                    )

            # Accuracy, F1 Score, and loss over the entire epoch
            val_f1_score = f1_score(all_val_targets, all_val_predictions)
            val_accuracy = accuracy_score(all_val_targets, all_val_predictions)
            precision = precision_score(all_val_targets, all_val_predictions)
            recall = recall_score(all_val_targets, all_val_predictions)

            # Compute confusion matrix
            conf_matrix = confusion_matrix(all_val_targets, all_val_predictions)
            # class_report = classification_report(all_val_targets, all_val_predictions, target_names=['invalid_imgs', 'valid_imgs'])
            class_report = classification_report(
                all_val_targets,
                all_val_predictions,
                labels=[0, 1],  # or [1, 0] depending on your label convention
                target_names=["invalid_imgs", "valid_imgs"],
                zero_division=0,  # avoids division by zero warnings
            )

            print(
                f"Epoch: {epoch+1}, Val Loss: {total_val_loss:.4f}, Val Accuracy: {val_accuracy*100:.4f}%, "
                f"Val F1 Score: {val_f1_score:.4f}, Val Precision Score: {precision:.4f}, Val Recall Score: {recall:.4f}, "
                f"\nConfusion matrix:\n",
                conf_matrix,
                f"\n",
                class_report,
            )
            output_file = "scripts/training_results.txt"
            if epoch == n_epochs - 1:

                # Open the file in append mode to add content without overwriting
                with open(output_file, "a") as f:
                    # Write the formatted output to the file
                    f.write(
                        f"Epoch: {epoch+1}, Val Loss: {total_val_loss:.4f}, Val Accuracy: {val_accuracy*100:.4f}%, "
                        f"Val F1 Score: {val_f1_score:.4f}, Val Precision Score: {precision:.4f}, Val Recall Score: {recall:.4f}, "
                        f"\nConfusion matrix:\n{conf_matrix}\n"
                        f"{class_report}\n\n"
                    )

            epoch_val_loss.append(total_val_loss)
            epoch_val_acc.append(val_accuracy * 100)

            if use_wandb:
                wandb.log(
                    {
                        "epoch": epoch + 1,
                        "train_loss": epoch_loss,
                        "train_accuracy": train_accuracy,
                        "train_f1_score": train_f1_score,
                        "val_loss": total_val_loss,
                        "val_accuracy": val_accuracy,
                        "val_f1_score": val_f1_score,
                        "val_precision": precision,
                        "val_recall": recall,
                    }
                )

            if total_val_loss < best_loss:
                best_loss = total_val_loss

                # Save checkpoint
                torch.save(
                    {
                        "epoch": epoch + 1,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "loss": best_loss,
                    },
                    ckpt_path,
                )

        scheduler.step(total_val_loss)

    # Load the best model weights
    model.load_state_dict(best_model_wts)

    # Finish the wandb run
    if use_wandb:
        wandb.finish()
    # return classified_arr
