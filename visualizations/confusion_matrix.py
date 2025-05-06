######### 2X2 CONFUSION MATRIX ##############

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay

# Manually defined confusion matrix
cm = np.array([[45, 3],  # True Positives, False Negatives
               [4, 140]])  # False Positives, True Negatives

fig, ax = plt.subplots(1, 1)

# Display the modified confusion matrix
disp = ConfusionMatrixDisplay(cm, display_labels=["Empty", "Not Empty"])
disp.plot(ax=ax, colorbar=False, cmap='Blues', text_kw=dict(fontsize=28))

ax.set_title('Empty vs Not Empty', fontsize=15)
ax.set_xlabel('Predicted value', fontsize=13)
ax.set_ylabel('Real value',fontsize=13)

plt.show()


######### 4X4 CONFUSION MATRIX ##############


# Manually defined 4x4 confusion matrix
cm = np.array([[41, 5, 2, 0],  # Class 1
               [4, 22, 0, 1],  # Class 2
               [4, 0, 10, 6],  # Class 3
               [0, 2, 3, 88]]) # Class 4

fig, ax = plt.subplots(1, 1, figsize=(6, 6))  # Adjust figure size

# Custom labels for 4 classes
labels = ["Empty", "Blurry", "Fragmented", "Valid"]

# Display the confusion matrix
disp = ConfusionMatrixDisplay(cm, display_labels=labels)
disp.plot(ax=ax, colorbar=True, cmap='Blues', text_kw=dict(fontsize=18))

# Adjust font sizes
ax.set_title('Multiclass Matrix', fontsize=15)
ax.set_xlabel('Predicted Value', fontsize=13)
ax.set_ylabel('Actual Value', fontsize=13)

# plt.show()

