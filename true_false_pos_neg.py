import pandas as pd
import json

# Load data
preds = pd.read_csv("dataset/inference.csv")
with open("dataset/metadata/verifications.json") as f:
    verifications = json.load(f)

# Get all label columns (ignore 'filename')
labels = [col for col in preds.columns if col != "filename"]

# Initialize metrics
results = {label.replace("_probability", ""): 
           {"true_positive": 0, "true_negative": 0, 
            "false_positive": 0, "false_negative": 0, 
            "verified": 0} 
           for label in labels}

# Iterate over verification entries only
for v in verifications:
    vid = v["model_id"]  # id in your JSON
    types = v.get("type", [])  # e.g., ["empty", "blurry"]

    # Find the corresponding prediction
    row = preds.loc[preds["filename"] == vid]
    if row.empty:
        continue  # skip if not found
    row = row.iloc[0]

    # Evaluate each label
    for label in labels:
        base_label = label.replace("_probability", "")
        prob = float(row[label])

        # Count as verified ONLY if this label appears in the verification types
        if base_label in types:
            results[base_label]["verified"] += 1

        # Compute TP / FP / FN / TN
        if prob >= 0.4 and base_label in types:
            results[base_label]["true_positive"] += 1
        elif prob >= 0.4 and base_label not in types:
            results[base_label]["false_positive"] += 1
        elif prob < 0.4 and base_label in types:
            results[base_label]["false_negative"] += 1
        else:  # prob < 0.4 and base_label not in types
            results[base_label]["true_negative"] += 1

# Print summary
print("Results:\n")
for label, stats in results.items():
    print(f"{label}: {stats}")
