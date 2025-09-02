import os
import torch
import wandb
from torch.optim.lr_scheduler import ReduceLROnPlateau
from bioscan_imgquality.models.train_eval import evaluation, training
from bioscan_imgquality.models.train_helper_functions import (
    compute_metrics,
    initialize_binary_model,
    open_config,
    set_seed,
)

config_path = "config.yaml"
cfg = open_config(config_path)
ckpt_path = cfg["multilabel"]["ckpt_path"]
os.makedirs("checkpoints", exist_ok=True)


def main_train_eval(train_loader, val_loader, n_epochs, target_cls, mode="binary", use_wandb=False):

    if mode == "binary":
        weight_decay = cfg["binary"]["weight_decay"]
    else:
        weight_decay = cfg["pipelined"]["weight_decay"]

    lr = cfg["binary"]["learning_rate"]
    patience = cfg["binary"]["lr_scheduler_patience"]
    factor = cfg["binary"]["lr_decay"]
    dropout = cfg["binary"]["dropout"]
    classes = cfg["global_classes"]["classes"]

    set_seed(seed=42)

    # Initialize the model,loss, optimizer,and training step function
    model, device = initialize_binary_model(dropout)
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
    best_classified_imgs = None
    best_unclassified_imgs = None

    if use_wandb:
        wandb.init(
            # track hyperparameters and run metadata
            config={"learning_rate": lr},
        )

    # Loop through each epoch
    for epoch in range(n_epochs):
        total_train_loss, _, _ = training(
            model, train_loader, loss_fn, act_fn, optimizer, device, mode="binary"
        )

        # Validation
        total_val_loss, all_val_targets, all_val_preds, classified, unclassified = (
            evaluation(model, val_loader, loss_fn, act_fn, device, mode="binary")
        )
        val_conf_matrix, val_class_report = compute_metrics(
            all_val_targets, all_val_preds, classes, target_cls=target_cls, mode="binary"
        )

        print(f"Epoch: {epoch+1}\n")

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
            best_classified_imgs = classified
            best_unclassified_imgs = unclassified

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
        "best_classified_imgs": best_classified_imgs,
        "best_unclassified_imgs": best_unclassified_imgs,
    }
