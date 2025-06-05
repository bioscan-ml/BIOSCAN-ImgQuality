import os
import torch
import wandb
from torch.optim.lr_scheduler import ReduceLROnPlateau
from bioscan_imgfilter.models.train_eval import evaluation, training
from bioscan_imgfilter.models.train_helper_functions import (
    compute_metrics,
    initialize_binary_model,
    get_binary_loss_fn,
    open_config,
    set_seed,
    write_training_results,
)


config_path = "bioscan_imgfilter/data_processing/config.yaml"
cfg = open_config(config_path)

ckpt_path = cfg["multilabel"]["ckpt_path"]
os.makedirs("checkpoints", exist_ok=True)


def main_train_eval(train_loader, val_loader, n_epochs, use_wandb=False):

    lr = cfg["global_finetuning_settings"]["learning_rate"]
    weight_decay = cfg["global_finetuning_settings"]["weight_decay"]
    patience = cfg["global_finetuning_settings"]["lr_scheduler_patience"]
    factor = cfg["global_finetuning_settings"]["lr_decay"]
    output_file = cfg["global_paths"]["training_results"]

    set_seed(seed=42)

    # Initialize the model,loss, optimizer,and training step function
    model, device = initialize_binary_model()
    loss_fn = get_binary_loss_fn()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = ReduceLROnPlateau(optimizer, "min", patience=patience, factor=factor)
    act_fn = torch.sigmoid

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

        total_train_loss, all_train_targets, all_train_preds = training(
            model, train_loader, loss_fn, act_fn, optimizer, device, mode="binary"
        )

        # Calculate metrics
        metrics = compute_metrics(
            all_train_targets, all_train_preds, exclusive_cls=False
        )
        train_f1_score, precision, recall, conf_matrix, class_report = metrics

        print(
            f"Epoch: {epoch+1}, Val Loss: {total_train_loss:.4f} "
            f"Train F1 Score: {train_f1_score:.4f}, Train Precision: {precision:.4f}, Train Recall: {recall:.4f}, "
        )

        # Validation
        total_val_loss, all_val_targets, all_val_preds = evaluation(
            model, val_loader, loss_fn, act_fn, device, mode="binary"
        )
        metrics = compute_metrics(all_val_targets, all_val_preds, exclusive_cls=False)

        if epoch == n_epochs - 1:
            write_training_results(output_file, metrics, total_val_loss, epoch)

            # # Save misclassified images during the last epoch
            # if epoch == n_epochs - 1:
            #     misclassified_imgs(
            #         input_batch, predicted_labels, target_labels_batch
            #     )

        val_f1_score, precision, recall, conf_matrix, class_report = metrics
        print(
            # f"Epoch: {epoch+1}, Val Loss: {total_val_loss:.4f}, Val Accuracy: {val_accuracy*100:.4f}%, "
            f"Val F1 Score: {val_f1_score:.4f}, Val Precision: {precision:.4f}, Val Recall: {recall:.4f}, "
            f"\nConfusion Matrix:\n",
            conf_matrix,
            f"\n",
            class_report,
        )

        if use_wandb:
            wandb.log(
                {
                    "epoch": epoch + 1,
                    "train_loss": total_train_loss,
                    "train_f1_score": train_f1_score,
                    "val_loss": total_val_loss,
                    "val_f1_score": val_f1_score,
                    "val_precision": precision,
                    "val_recall": recall,
                    "val_loss": total_val_loss,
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
