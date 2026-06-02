"""
evaluate.py — Model Evaluation
NHAI Hackathon · BlazeFace-inspired Face Detector

Loads best_model.keras and evaluates on the validation split.
Produces:
  - Three numerical metrics: confidence accuracy, mean IoU, landmark MAE
  - evaluation_samples.png  : 3×3 grid — box + landmarks overlaid
  - crop_samples_112.png    : the same 9 faces as 112×112 crops
                              (what the recognition model will actually receive)
"""

import numpy as np
import tensorflow as tf
import cv2
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from sklearn.model_selection import train_test_split

# ── Load data — EXACT same split as train.py ─────────────────────────────────
# random_state=42 and stratify must match train.py or you may leak training
# samples into the validation set.

X      = np.load("X_train.npy")
y_box  = np.load("y_box.npy")
y_lmk  = np.load("y_lmk.npy")
y_conf = np.load("y_conf.npy")

idx = np.arange(len(X))
_, va_idx = train_test_split(
    idx, test_size=0.2, random_state=42,
    stratify=(y_conf[:, 0] > 0.5).astype(int)
)

X_va  = X[va_idx]
yb_va = y_box[va_idx]
yl_va = y_lmk[va_idx]
yc_va = y_conf[va_idx]

print(f"Validation set: {len(X_va)} samples")

# ── Load model ────────────────────────────────────────────────────────────────

model = tf.keras.models.load_model("best_model.keras", compile=False)

# ── Run predictions ───────────────────────────────────────────────────────────
# model.predict on a 3-output model returns a list of 3 numpy arrays.
# Unpack them explicitly — do NOT use predictions[0] as a single array.

print("Running predictions…")
box_pred, lmk_pred, conf_pred = model.predict(X_va, batch_size=64, verbose=1)

# box_pred   (N, 4)   [cx, cy, w, h]              all in [0, 1]
# lmk_pred   (N, 10)  5 x (x, y) landmark pairs   all in [0, 1]
# conf_pred  (N, 1)   face-present probability     in [0, 1]

# ── Metrics ───────────────────────────────────────────────────────────────────

def compute_iou(b1, b2):
    """IoU between two boxes in [cx, cy, w, h] format."""
    x1 = max(b1[0] - b1[2] / 2, b2[0] - b2[2] / 2)
    y1 = max(b1[1] - b1[3] / 2, b2[1] - b2[3] / 2)
    x2 = min(b1[0] + b1[2] / 2, b2[0] + b2[2] / 2)
    y2 = min(b1[1] + b1[3] / 2, b2[1] + b2[3] / 2)
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = b1[2] * b1[3] + b2[2] * b2[3] - inter
    return inter / (union + 1e-7)


pos_mask     = yc_va[:, 0] > 0.5
conf_correct = ((conf_pred[:, 0] > 0.5) == pos_mask).mean()

ious = np.array([
    compute_iou(box_pred[i], yb_va[i])
    for i in range(len(X_va)) if pos_mask[i]
])

lmk_mae = np.mean(np.abs(lmk_pred[pos_mask] - yl_va[pos_mask]))

print(f"\n=== Evaluation Results ===")
print(f"Confidence accuracy : {conf_correct * 100:.1f}%")
print(f"  (how often face / no-face decision is correct)")
print()
print(f"Mean IoU (positive) : {ious.mean():.4f}")
print(f"  IoU > 0.5         : {(ious > 0.5).mean() * 100:.1f}%  <- acceptable")
print(f"  IoU > 0.7         : {(ious > 0.7).mean() * 100:.1f}%  <- good")
print(f"  IoU > 0.9         : {(ious > 0.9).mean() * 100:.1f}%  <- excellent")
print()
print(f"Landmark MAE        : {lmk_mae:.4f}")
print(f"  (< 0.05 is good for pseudo-landmarks)")

# ── Helper: crop face to 112 x 112 ───────────────────────────────────────────

def crop_face_112_from_normalised(img_float, cx, cy, w, h, margin=0.10):
    """
    Crops the predicted face box from a 128x128 float32 [0,1] image and
    resizes the crop to 112 x 112.

    The margin adds 10% padding on every side so the face is not clipped tight.
    In the real app, crop_face_112() in convert_to_tflite.py does the same
    thing on the full original camera frame.
    """
    H, W = img_float.shape[:2]   # both 128

    face_cx = cx * W
    face_cy = cy * H
    face_w  = w  * W  * (1 + margin)
    face_h  = h  * H  * (1 + margin)

    x1 = int(np.clip(face_cx - face_w / 2, 0, W - 1))
    y1 = int(np.clip(face_cy - face_h / 2, 0, H - 1))
    x2 = int(np.clip(face_cx + face_w / 2, 1, W))
    y2 = int(np.clip(face_cy + face_h / 2, 1, H))

    if x2 <= x1 or y2 <= y1:
        return None

    crop_uint8 = (img_float[y1:y2, x1:x2] * 255).astype(np.uint8)
    return cv2.resize(crop_uint8, (112, 112), interpolation=cv2.INTER_LINEAR)

# ── Visualisation 1: detection grid (box + landmarks) ────────────────────────

pos_indices = np.where(pos_mask)[0]
sample_idx  = np.random.choice(pos_indices, min(9, len(pos_indices)), replace=False)

fig, axes = plt.subplots(3, 3, figsize=(12, 12))

for i, si in enumerate(sample_idx):
    ax = axes[i // 3][i % 3]
    img = X_va[si]
    H, W = img.shape[:2]
    ax.imshow(img)

    def draw_box(box, color):
        cx, cy, bw, bh = box
        ax.add_patch(patches.Rectangle(
            ((cx - bw / 2) * W, (cy - bh / 2) * H),
            bw * W, bh * H,
            linewidth=2, edgecolor=color, facecolor='none'
        ))

    draw_box(yb_va[si],    'green')
    draw_box(box_pred[si], 'red')

    pts = lmk_pred[si].reshape(5, 2)
    ax.scatter(pts[:, 0] * W, pts[:, 1] * H, c='cyan', s=30, zorder=5)

    score = compute_iou(box_pred[si], yb_va[si])
    ax.set_title(
        f"IoU: {score:.2f}  conf: {conf_pred[si, 0]:.2f}",
        fontsize=9,
        color='green' if score > 0.5 else 'red'
    )
    ax.axis('off')

plt.suptitle(
    "Green = Ground truth  |  Red = Predicted box  |  Cyan dots = Landmarks",
    fontsize=11
)
plt.tight_layout()
plt.savefig("evaluation_samples.png")
plt.show()
print("Saved -> evaluation_samples.png")

# ── Visualisation 2: 112 x 112 crop grid ─────────────────────────────────────
# Shows exactly what the face recognition model will receive.
# If these look correct (face centred, no major clipping), your pipeline
# is working end-to-end.

fig2, axes2 = plt.subplots(3, 3, figsize=(9, 9))

for i, si in enumerate(sample_idx):
    ax = axes2[i // 3][i % 3]
    cx, cy, bw, bh = box_pred[si]
    crop = crop_face_112_from_normalised(X_va[si], cx, cy, bw, bh)

    if crop is not None:
        ax.imshow(crop)
        ax.set_title(
            f"conf: {conf_pred[si, 0]:.2f}",
            fontsize=9,
            color='green' if conf_pred[si, 0] > 0.5 else 'red'
        )
    else:
        ax.set_facecolor('#222')
        ax.text(56, 56, "no crop", color='white',
                ha='center', va='center', fontsize=9)

    ax.set_xticks([]); ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_edgecolor('#aaa')
        spine.set_linewidth(1.5)

plt.suptitle(
    "112 x 112 face crops  --  what the recognition model receives",
    fontsize=11
)
plt.tight_layout()
plt.savefig("crop_samples_112.png")
plt.show()
print("Saved -> crop_samples_112.png")
print("\nIf the faces in crop_samples_112.png look centred and unclipped,")
print("your face detection pipeline is working correctly end-to-end.")
