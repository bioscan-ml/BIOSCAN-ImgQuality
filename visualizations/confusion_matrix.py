######### 2X2 CONFUSION MATRIX ##############

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay

# Manually defined confusion matrix
cm = np.array(
    [[ 239,6],[ 12,181]] # True Positives, False Negatives
)  # False Positives, True Negatives

fig, ax = plt.subplots(1, 1)

# Display the modified confusion matrix
disp = ConfusionMatrixDisplay(cm, display_labels=["Valid", "Invalid"])
disp.plot(ax=ax, colorbar=False, cmap="Blues", text_kw=dict(fontsize=28))

ax.set_title("Valid vs Invalid", fontsize=15)
ax.set_xlabel("Predicted value", fontsize=13)
ax.set_ylabel("Real value", fontsize=13)

plt.show()


######### 4X4 CONFUSION MATRIX ##############


# Manually defined 4x4 confusion matrix
cm = np.array(
    [
        [113, 3, 0, 1],  # Class 1
        [6, 33, 2, 9],  # Class 2
        [0, 6, 8, 12],  # Class 3
        [0, 1, 2, 242],
    ]
)  # Class 4

fig, ax = plt.subplots(1, 1, figsize=(6, 6))  # Adjust figure size

# Custom labels for 4 classes
labels = ["Empty", "Blurry", "Fragmented", "Valid"]

# Display the confusion matrix
disp = ConfusionMatrixDisplay(cm, display_labels=labels)
disp.plot(ax=ax, colorbar=True, cmap="Blues", text_kw=dict(fontsize=18))

# Adjust font sizes
ax.set_title("Multiclass Matrix", fontsize=15)
ax.set_xlabel("Predicted Value", fontsize=13)
ax.set_ylabel("Actual Value", fontsize=13)

# plt.show()
