import os
import pandas as pd


def update_annotation_labels_and_filter_val(ann_splits, id_to_class_map, val_anns_pth, classified, cls):

    for ann_path in ann_splits:
        df = pd.read_csv(ann_path)

        # Remove already classified images from validation
        if ann_path == val_anns_pth:
            df = df[~df["filename"].isin(classified)]
        
        # Update labels
        for idx, ref_row in df.iterrows():
            img_path = ref_row["filename"]
            img_basename = os.path.splitext(os.path.basename(img_path))[0]

            if id_to_class_map[img_basename][0] != cls:
                df.at[idx, "label"] = 0
            else:
                df.at[idx, "label"] = 1

        # Save updated CSV
        df.to_csv(ann_path, index=False)

