import torch
from tqdm import tqdm


def evaluation(model, val_loader, loss_fn, act_fn, device, mode="binary"):
    model.eval()
    total_val_loss = 0
    all_val_predictions = []
    all_val_targets = []
    classified = []
    unclassified = []

    with torch.no_grad():
        for uncropped_batch, cropped_batch, target_batch, paths in val_loader:

            uncropped_batch = uncropped_batch.to(device)
            cropped_batch = cropped_batch.to(device)

            # Adjust target formatting based on mode
            if mode == "binary":
                target_batch = target_batch.unsqueeze(1).float().to(device)
            elif mode == "multiclass":
                target_batch = target_batch.long().to(device)
            elif mode == "multilabel":
                target_batch = target_batch.float().to(device)

            # Forward pass
            # logits = model(uncropped_batch, cropped_batch) # shared backbone (cropped + uncropped)
            logits = model(uncropped_batch) # uncropped only 

            val_loss = loss_fn(logits, target_batch)
            total_val_loss += val_loss.item() / len(val_loader)

            # Prediction logic
            if mode == "binary" or mode == "multilabel":
                predicted_labels = act_fn(logits) > 0.5
            elif mode == "multiclass":
                predicted_labels = torch.argmax(logits, dim=1)

            # Detach and convert to CPU numpy
            preds = predicted_labels.cpu().numpy()
            targets = target_batch.cpu().numpy()

            # Detach for metrics
            all_val_targets.extend(target_batch.cpu().numpy())
            all_val_predictions.extend(predicted_labels.cpu().numpy())

            if mode == "binary":
                for i in range(len(paths)):
                    pred_label = int(preds[i])
                    true_label = int(targets[i])
                    relative_path = "/".join(paths[i].split("/")[-2:])

                    if pred_label == 0:
                        classified.append(
                            {
                                "path": relative_path,
                                "pred": pred_label,
                                "true": true_label,
                            }
                        )

                    else:
                        unclassified.append(
                            {
                                "path": relative_path,
                                "pred": pred_label,
                                "true": true_label,
                            }
                        )

    return (
        total_val_loss,
        all_val_targets,
        all_val_predictions,
        classified,
        unclassified,
    )


def training(model, train_loader, loss_fn, act_fn, optimizer, device, mode="binary"):
    epoch_loss = 0
    all_train_targets = []
    all_train_predictions = []

    model.train()
    for uncropped_batch, cropped_batch, target_batch, path in tqdm(train_loader, total=len(train_loader)):
        uncropped_batch = uncropped_batch.to(device)
        cropped_batch = cropped_batch.to(device)

        # Set target format
        if mode == "binary":
            target_batch = target_batch.unsqueeze(1).float().to(device)
        elif mode == "multiclass":
            target_batch = target_batch.long().to(device)
        else:  # multilabel
            target_batch = target_batch.float().to(device)

        # Forward pass

        # for shared backbone (Cropped + uncropped)
        # logits = model(uncropped_batch, cropped_batch)

        # for only uncropped
        logits = model(uncropped_batch)


        # Compute loss
        loss = loss_fn(logits, target_batch)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        epoch_loss += loss.item() / len(train_loader)

        # Predictions
        with torch.no_grad():
            if mode == "binary":
                predicted_labels = act_fn(logits) > 0.5
            elif mode == "multiclass":
                predicted_labels = act_fn(logits, dim=1)
            elif mode == "multilabel":
                predicted_labels = act_fn(logits) > 0.5

        all_train_targets.extend(target_batch.cpu().numpy())
        all_train_predictions.extend(predicted_labels.cpu().numpy())

    return epoch_loss, all_train_targets, all_train_predictions
