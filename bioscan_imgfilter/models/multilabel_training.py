import torch
import os
import wandb
from tqdm import tqdm
from torch.optim.lr_scheduler import ReduceLROnPlateau
import yaml
from bioscan_imgfilter.models.training_helperFunctions import (
    initialize_multi_class_label_model,
    train_step,
    set_seed,
    misclassified_imgs,
)
from sklearn.metrics import (
    classification_report,
    multilabel_confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    # accuracy_score,
)

config_path = "bioscan_imgfilter/data_processing/config.yaml"
with open(config_path, "r") as file:
    cfg = yaml.safe_load(file)

ckpt_path = cfg["multilabel"]["ckpt_path"]
os.makedirs("checkpoints", exist_ok=True)


def train_model(train_loader, val_loader, n_epochs, n_classes, use_wandb=False):

    lr = cfg["global_finetuning_settings"]["learning_rate"]
    weight_decay = cfg["global_finetuning_settings"]["weight_decay"]
    patience = cfg["global_finetuning_settings"]["lr_scheduler_patience"]
    factor = cfg["global_finetuning_settings"]["lr_decay"]

    set_seed(seed=42)
    # Initialize the model, loss, optimizer, and training step function
    model, device = initialize_multi_class_label_model(n_classes=n_classes)
    loss_fn = torch.nn.BCEWithLogitsLoss()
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
            config={"learning_rate": 0.001},
        )

    # Loop through each epoch
    for epoch in range(n_epochs):
        epoch_loss = 0
        all_train_targets = []
        all_train_predictions = []

        # Training loop
        model.train()
        for i, data in tqdm(enumerate(train_loader), total=len(train_loader)):
            input_batch, target_labels_batch, path = data
            input_batch = input_batch.to(device)
            target_labels_batch = target_labels_batch.to(device)

            # Perform training step
            loss = train_step(
                model, optimizer, loss_fn, input_batch, target_labels_batch
            )
            epoch_loss += loss.item() / len(train_loader)

            # Get model predictions
            input_predictions = model(input_batch)
            predicted_labels = torch.sigmoid(input_predictions) > 0.6

            all_train_targets.extend(target_labels_batch.cpu().numpy())
            all_train_predictions.extend(predicted_labels.cpu().numpy())

        # Calculate metrics
        # train_accuracy = accuracy_score(all_train_targets, all_train_predictions)
        train_f1_score = f1_score(
            all_train_targets, all_train_predictions, average="weighted"
        )

        print(
            f"\nEpoch: {epoch+1}, Train Loss: {epoch_loss:.4f}, Train F1 Score: {train_f1_score:.4f}"
        )
        # epoch_train_acc.append(train_accuracy * 100)
        epoch_train_loss.append(epoch_loss)

        # Validation loop
        model.eval()
        with torch.no_grad():
            total_val_loss = 0
            all_val_predictions = []
            all_val_targets = []

            for input_batch, target_labels_batch, path in val_loader:
                input_batch = input_batch.to(device)
                target_labels_batch = target_labels_batch.to(device)

                input_predictions = model(input_batch)
                val_loss = loss_fn(input_predictions, target_labels_batch)
                total_val_loss += val_loss.item() / len(val_loader)

                predicted_labels = torch.sigmoid(input_predictions) > 0.6

                all_val_targets.extend(target_labels_batch.cpu().numpy())
                all_val_predictions.extend(predicted_labels.cpu().numpy())

                # if epoch == n_epochs - 1:
                # misclassified_imgs(
                #     input_batch, predicted_labels, target_labels_batch
                # )
                # Open the file in append mode to add content without overwriting

            # Calculate validation metrics
            val_f1_score = f1_score(
                all_val_targets, all_val_predictions, average="weighted"
            )
            # val_accuracy = accuracy_score(all_val_targets, all_val_predictions)
            precision = precision_score(
                all_val_targets, all_val_predictions, average="weighted"
            )
            recall = recall_score(
                all_val_targets, all_val_predictions, average="weighted"
            )

            microval_f1_score = f1_score(
                all_val_targets, all_val_predictions, average="micro"
            )
            # val_accuracy = accuracy_score(all_val_targets, all_val_predictions)
            microprecision = precision_score(
                all_val_targets, all_val_predictions, average="micro"
            )
            microrecall = recall_score(
                all_val_targets, all_val_predictions, average="micro"
            )

            macroval_f1_score = f1_score(
                all_val_targets, all_val_predictions, average="macro"
            )
            # val_accuracy = accuracy_score(all_val_targets, all_val_predictions)
            macroprecision = precision_score(
                all_val_targets, all_val_predictions, average="macro"
            )
            macrorecall = recall_score(
                all_val_targets, all_val_predictions, average="macro"
            )

            conf_matrix = multilabel_confusion_matrix(
                all_val_targets, all_val_predictions
            )
            class_report = classification_report(all_val_targets, all_val_predictions)

            output_file = "scripts/training_results.txt"
            if epoch == n_epochs - 1:
                if os.path.isfile(output_file):
                    os.remove(output_file)

                # Open the file in append mode to add content without overwriting
                with open(output_file, "a") as f:
                    # Write the formatted output to the file
                    f.write(
                        # f"Epoch: {epoch+1}, Val Loss: {total_val_loss:.4f}, Val Accuracy: {val_accuracy*100:.4f}%, "
                        f"Val Weighted F1 Score: {val_f1_score:.4f}, Val Weighted Precision Score: {precision:.4f}, Val Weighted Recall Score: {recall:.4f}, "
                        f"Val Micro F1 Score: {microval_f1_score:.4f}, Val Micro Precision Score: {microprecision:.4f}, Val Micro Recall Score: {microrecall:.4f}, "
                        f"Val Macro F1 Score: {macroval_f1_score:.4f}, Val Macro Precision Score: {macroprecision:.4f}, Val Macro Recall Score: {macrorecall:.4f}, "
                        f"\nConfusion matrix:\n{conf_matrix}\n"
                        f"{class_report}\n\n"
                    )

            print(
                # f"Epoch: {epoch+1}, Val Loss: {total_val_loss:.4f}, Val Accuracy: {val_accuracy*100:.4f}%, "
                f"Val F1 Score: {val_f1_score:.4f}, Val Precision: {precision:.4f}, Val Recall: {recall:.4f}, "
                f"\nConfusion Matrix:\n",
                conf_matrix,
                f"\n",
                class_report,
            )

            epoch_val_loss.append(total_val_loss)
            # epoch_val_acc.append(val_accuracy * 100)

            if use_wandb:
                wandb.log(
                    {
                        "epoch": epoch + 1,
                        "train_loss": epoch_loss,
                        # "train_accuracy": train_accuracy,
                        "train_f1_score": train_f1_score,
                        "val_loss": total_val_loss,
                        # "val_accuracy": val_accuracy,
                        "val_f1_score": val_f1_score,
                        "val_precision": precision,
                        "val_recall": recall,
                    }
                )

            if total_val_loss < best_loss:
                best_loss = total_val_loss
                best_model_wts = model.state_dict()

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

    if use_wandb:
        wandb.finish()

    return model, epoch_train_loss, epoch_val_loss, epoch_train_acc, epoch_val_acc
