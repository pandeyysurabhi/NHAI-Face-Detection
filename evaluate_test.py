"""
evaluate_test.py — Final Honest Evaluation on Held-Out Test Set
NHAI Hackathon · BlazeFace-inspired Face Detector

Run this ONLY ONCE at the very end, after training is completely finished.

The golden rule of ML evaluation:
  - evaluate.py    → uses the 20% validation split from WIDER_train
                     used DURING development to check progress
  - evaluate_test.py → uses WIDER_val images, never seen at all
                       used ONCE AT THE END to get your final honest numbers
                       these are the numbers you put in your presentation

Never use test set results to make decisions about the model
(e.g. "the test score was low so I changed the architecture").
The moment you do that, the test set becomes a second validation set
and your reported numbers are no longer honest.
"""

import numpy as np
import tensorflow as tf
import cv2
import matplotlib.pyplot as plt
import matplotlib.patches as patches

# ── Load the completely held-out test set ─────────────────────────────────────

print("Loading test set…")
X_test      = np.load("X_test.npy")
y_box_test  = np.load("y_box_test.npy")
y_lmk_test  = np.load("y_lmk_test.npy")
y_conf_test = np.load("y_conf_test.npy")

n_pos = int((y_conf_test[:, 0] > 0.5).sum())
n_neg = len(y_conf_test) - n_pos
print(f"Test set: {len(X_test)} samples  ({n_pos} positive, {n_neg} negative)")

# ── Load the best trained model ───────────────────────────────────────────────

model = tf.keras.models.load_model("best_model.keras", compile=False)

# ── Run predictions ───────────────────────────────────────────────────────────

print("Running predictions on test set…")
box_pred, lmk_pred, conf_pred = model.predict(X_test, batch_size=64, verbose=1)

# ── Metrics ───────────────────────────────────────────────────────────────────

def compute_iou(b1, b2):
    x1 = max(b1[0] - b1[2] / 2, b2[0] - b2[2] / 2)
    y1 = max(b1[1] - b1[3] / 2, b2[1] - b2[3] / 2)
    x2 = min(b1[0] + b1[2] / 2, b2[0] + b2[2] / 2)
    y2 = min(b1[1] + b1[3] / 2, b2[1] + b2[3] / 2)
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = b1[2] * b1[3] + b2[2] * b2[3] - inter
    return inter / (union + 1e-7)


pos_mask     = y_conf_test[:, 0] > 0.5
conf_correct = ((conf_pred[:, 0] > 0.5) == pos_mask).mean()

ious = np.array([
    compute_iou(box_pred[i], y_box_test[i])
    for i in range(len(X_test)) if pos_mask[i]
])

lmk_mae = np.mean(np.abs(lmk_pred[pos_mask] - y_lmk_test[pos_mask]))

# ── Print final report ────────────────────────────────────────────────────────

print(f"""
╔══════════════════════════════════════════════════════╗
║         FINAL TEST SET RESULTS  (WIDER_val)          ║
║         These are your presentation numbers.         ║
╠══════════════════════════════════════════════════════╣
║  Total test samples    : {len(X_test):>6}                      ║
║    Positive (face)     : {n_pos:>6}                      ║
║    Negative (no face)  : {n_neg:>6}                      ║
╠══════════════════════════════════════════════════════╣
║  Confidence accuracy   : {conf_correct*100:>5.1f}%                     ║
║  (correct face/no-face decisions)                    ║
╠══════════════════════════════════════════════════════╣
║  Bounding Box IoU                                    ║
║    Mean IoU            : {ious.mean():>5.4f}                     ║
║    IoU > 0.5           : {(ious>0.5).mean()*100:>5.1f}%  (acceptable)       ║
║    IoU > 0.7           : {(ious>0.7).mean()*100:>5.1f}%  (good)             ║
║    IoU > 0.9           : {(ious>0.9).mean()*100:>5.1f}%  (excellent)        ║
╠══════════════════════════════════════════════════════╣
║  Landmark MAE          : {lmk_mae:>6.4f}                    ║
║  (< 0.05 is good for pseudo-landmarks)               ║
╚══════════════════════════════════════════════════════╝
""")

# ── Breakdown by face size ────────────────────────────────────────────────────
# WIDER FACE has faces of very different sizes — large faces near camera,
# tiny faces in crowd shots. This breakdown tells you where your model
# struggles, which is useful to mention in the presentation.

small_mask  = pos_mask & (y_box_test[:, 2] * y_box_test[:, 3] < 0.04)   # box area < 4%
medium_mask = pos_mask & (y_box_test[:, 2] * y_box_test[:, 3] >= 0.04) \
                       & (y_box_test[:, 2] * y_box_test[:, 3] < 0.20)
large_mask  = pos_mask & (y_box_test[:, 2] * y_box_test[:, 3] >= 0.20)

def mean_iou_for_mask(mask):
    indices = np.where(mask)[0]
    if len(indices) == 0:
        return float('nan'), 0
    vals = [compute_iou(box_pred[i], y_box_test[i]) for i in indices]
    return float(np.mean(vals)), len(indices)

iou_s, n_s = mean_iou_for_mask(small_mask)
iou_m, n_m = mean_iou_for_mask(medium_mask)
iou_l, n_l = mean_iou_for_mask(large_mask)

print("IoU breakdown by face size in image:")
print(f"  Small  (area <  4%)  n={n_s:4d}  mean IoU = {iou_s:.4f}")
print(f"  Medium (area  4-20%) n={n_m:4d}  mean IoU = {iou_m:.4f}")
print(f"  Large  (area > 20%)  n={n_l:4d}  mean IoU = {iou_l:.4f}")
print()
print("Note: lower IoU on small faces is expected for a 128×128 input model.")
print("For NHAI field use, workers will be close to the camera → large faces.")

# ── Save test visualisation ───────────────────────────────────────────────────

pos_indices = np.where(pos_mask)[0]
sample_idx  = np.random.choice(pos_indices, min(9, len(pos_indices)), replace=False)

fig, axes = plt.subplots(3, 3, figsize=(12, 12))

for i, si in enumerate(sample_idx):
    ax = axes[i // 3][i % 3]
    img = X_test[si]
    H, W = img.shape[:2]
    ax.imshow(img)

    def draw_box(box, color):
        cx, cy, bw, bh = box
        ax.add_patch(patches.Rectangle(
            ((cx - bw / 2) * W, (cy - bh / 2) * H),
            bw * W, bh * H,
            linewidth=2, edgecolor=color, facecolor='none'
        ))

    draw_box(y_box_test[si], 'green')
    draw_box(box_pred[si],   'red')

    pts = lmk_pred[si].reshape(5, 2)
    ax.scatter(pts[:, 0] * W, pts[:, 1] * H, c='cyan', s=30, zorder=5)

    score = compute_iou(box_pred[si], y_box_test[si])
    ax.set_title(
        f"IoU: {score:.2f}  conf: {conf_pred[si, 0]:.2f}",
        fontsize=9, color='green' if score > 0.5 else 'red'
    )
    ax.axis('off')

plt.suptitle("TEST SET  |  Green = Ground truth  |  Red = Predicted  |  Cyan = Landmarks",
             fontsize=10)
plt.tight_layout()
plt.savefig("test_evaluation_samples.png")
plt.show()
print("Saved -> test_evaluation_samples.png")
