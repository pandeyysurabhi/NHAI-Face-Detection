"""
build_test_set.py — Build the held-out test set from WIDER_val
NHAI Hackathon · BlazeFace-inspired Face Detector

Run ONCE after preprocess.py finishes.
Uses WIDER_val images — never seen during training or validation.
These are your final honest evaluation numbers for the presentation.

Produces:
  X_test.npy
  y_box_test.npy
  y_lmk_test.npy
  y_conf_test.npy
  y_bweight_test.npy
"""

import os
import numpy as np
from preprocess import build_dataset

VAL_ANN = "wider_face_split/wider_face_val_bbx_gt.txt"
VAL_IMG = "WIDER_val/images"

if not os.path.exists(VAL_ANN):
    raise FileNotFoundError(
        f"Could not find {VAL_ANN}\n"
        "Make sure wider_face_split.zip and WIDER_val.zip are extracted."
    )

print("Building test set from WIDER_val...")

X_test, y_box_test, y_lmk_test, y_conf_test, y_bweight_test = build_dataset(
    VAL_ANN, VAL_IMG,
    max_samples=99999,
    neg_ratio=0.25
)

np.save("X_test.npy",         X_test)
np.save("y_box_test.npy",     y_box_test)
np.save("y_lmk_test.npy",     y_lmk_test)
np.save("y_conf_test.npy",    y_conf_test)
np.save("y_bweight_test.npy", y_bweight_test)

n_pos = int((y_conf_test[:, 0] > 0.5).sum())
n_neg = len(y_conf_test) - n_pos

print(f"\nTest set saved:")
print(f"  X_test.npy            {X_test.shape}")
print(f"  y_box_test.npy        {y_box_test.shape}")
print(f"  y_lmk_test.npy        {y_lmk_test.shape}")
print(f"  y_conf_test.npy       {y_conf_test.shape}")
print(f"  y_bweight_test.npy    {y_bweight_test.shape}")
print(f"  Positive: {n_pos}  Negative: {n_neg}  Total: {len(X_test)}")
