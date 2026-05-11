import torch
import os
import wandb
from torch.optim.lr_scheduler import ReduceLROnPlateau
from bioscan_imgquality.models.train_eval import evaluation, training
from bioscan_imgquality.models.train_helper_functions import (
    compute_metrics,
    initialize_shared_dual_stream_model,
    initialize_multi_class_label_model,
    open_config,
    set_seed,
)

config_path = "config.yaml"
cfg = open_config(config_path)

ckpt_path = cfg["multilabel"]["ckpt_path"]
os.makedirs("checkpoints", exist_ok=True)


def main_train_eval(train_loader, val_loader, n_epochs, use_wandb=False):

    lr = cfg["multilabel"]["learning_rate"]
    weight_decay = cfg["multilabel"]["weight_decay"]
    patience = cfg["multilabel"]["lr_scheduler_patience"]
    factor = cfg["multilabel"]["lr_decay"]
    dropout = cfg["multilabel"]["dropout"]
    classes = cfg["global_classes"]["classes"]

    set_seed(seed=42)
    # Initialize the model, loss, optimizer, and training step function
    # model, device = initialize_multi_class_label_model(dropout, len(classes))
    model, device = initialize_shared_dual_stream_model(dropout, len(classes))

    loss_fn = torch.nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = ReduceLROnPlateau(optimizer, "min", patience=patience, factor=factor)
    act_fn = torch.sigmoid

    # Initialize variables for tracking the best model weights and loss
    best_model_wts = model.state_dict()
    best_loss = float("inf")
    best_epoch = 0
    best_val_class_report = None
    best_val_conf_matrix = None

    if use_wandb:
        wandb.init(
            config={"learning_rate": lr},
        )

    # Loop through each epoch
    for epoch in range(n_epochs):

        total_train_loss, all_train_targets, all_train_preds = training(
            model, train_loader, loss_fn, act_fn, optimizer, device, mode="multilabel"
        )

        # Validation
        total_val_loss, all_val_targets, all_val_preds, _, _ = evaluation(
            model, val_loader, loss_fn, act_fn, device, mode="multilabel"
        )
        val_conf_matrix, val_class_report = compute_metrics(
            all_val_targets, all_val_preds, classes, target_cls=None, mode="multilabel"
        )

        print(
            f"Epoch: {epoch+1}\n"
            f"Val Loss: {total_val_loss:.4f}\n "
            f"Val Class Report: {val_class_report}\n",
            f"Val Confusion Matrix\n {val_conf_matrix}\n",
        )

        if use_wandb:
            wandb.log(
                {
                    "epoch": epoch + 1,
                    "train_loss": total_train_loss,
                    "val_loss": total_val_loss,
                }
            )

        if total_val_loss < best_loss:
            best_loss = total_val_loss
            best_epoch = epoch + 1
            best_model_wts = model.state_dict()
            best_val_class_report = val_class_report
            best_val_conf_matrix = val_conf_matrix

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

    return {
        "best_epoch": best_epoch,
        "best_val_loss": round(best_loss, 4),
        "val_class_report": best_val_class_report,
        "val_conf_matrix": best_val_conf_matrix,
    }
