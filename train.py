"""
train.py — Training Script
NHAI Hackathon · BlazeFace-inspired Face Detector
 
Key improvements over previous version:
  1. Weighted box loss: L1 + IoU, weighted by face size
  2. Rich augmentation for large-face samples (the NHAI use case)
  3. Oversampling: large-face samples appear 3x per epoch,
     medium-face samples appear 2x, tiny-face samples appear 1x
     This increases effective training data without any fake images
"""
 
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from model import build_face_detection_model
 
# ── 1. Load data ──────────────────────────────────────────────────────────────
 
print("Loading data...")
X         = np.load("X_train.npy")    # (N, 128, 128, 3)
y_box     = np.load("y_box.npy")      # (N, 4)
y_lmk     = np.load("y_lmk.npy")     # (N, 10)
y_conf    = np.load("y_conf.npy")     # (N, 1)
y_bweight = np.load("y_bweight.npy")  # (N,)
 
n_pos = int((y_conf[:, 0] > 0.5).sum())
n_neg = len(y_conf) - n_pos
print(f"Loaded {len(X)} samples  |  {n_pos} positive  {n_neg} negative")
 
# ── 2. Train / validation split ───────────────────────────────────────────────
 
idx = np.arange(len(X))
tr_idx, va_idx = train_test_split(
    idx, test_size=0.2, random_state=42,
    stratify=(y_conf[:, 0] > 0.5).astype(int)
)
 
X_tr,  X_va  = X[tr_idx],          X[va_idx]
yb_tr, yb_va = y_box[tr_idx],      y_box[va_idx]
yl_tr, yl_va = y_lmk[tr_idx],      y_lmk[va_idx]
yc_tr, yc_va = y_conf[tr_idx],     y_conf[va_idx]
yw_tr, yw_va = y_bweight[tr_idx],  y_bweight[va_idx]
 
print(f"Train: {len(X_tr)}  Val: {len(X_va)}")
 
# ── 3. Oversampling ───────────────────────────────────────────────────────────
# Large-face samples are repeated in the training index list so they appear
# more often per epoch. No new images are created — the same images are seen
# multiple times with DIFFERENT random augmentations each time they appear,
# which is not the same as just repeating identical data.
#
# Oversampling rates:
#   weight >= 0.5  (large face,  area >= 12.5% of image)  -> seen 3x per epoch
#   weight >= 0.2  (medium face, area >=  5%   of image)  -> seen 2x per epoch
#   weight <  0.2  (tiny face)                            -> seen 1x per epoch
 
large_idx  = np.where(yw_tr >= 0.5)[0]
medium_idx = np.where((yw_tr >= 0.2) & (yw_tr < 0.5))[0]
tiny_idx   = np.where(yw_tr <  0.2)[0]
 
# Build oversampled index: large x3, medium x2, tiny x1
oversampled_idx = np.concatenate([
    tiny_idx,
    medium_idx, medium_idx,
    large_idx,  large_idx,  large_idx
])
 
print(f"\nOversampling breakdown:")
print(f"  Large  face samples (weight >= 0.5): {len(large_idx):5d}  x3 = {len(large_idx)*3:5d}")
print(f"  Medium face samples (weight >= 0.2): {len(medium_idx):5d}  x2 = {len(medium_idx)*2:5d}")
print(f"  Tiny   face samples (weight <  0.2): {len(tiny_idx):5d}  x1 = {len(tiny_idx):5d}")
print(f"  Total per epoch:                           {len(oversampled_idx):5d}")
print(f"  (vs original {len(X_tr)} without oversampling)\n")
 
# ── 4. Loss functions ─────────────────────────────────────────────────────────
 
def _iou_per_sample(bt, bp):
    tx1 = bt[:, 0] - bt[:, 2] / 2;  ty1 = bt[:, 1] - bt[:, 3] / 2
    tx2 = bt[:, 0] + bt[:, 2] / 2;  ty2 = bt[:, 1] + bt[:, 3] / 2
    px1 = bp[:, 0] - bp[:, 2] / 2;  py1 = bp[:, 1] - bp[:, 3] / 2
    px2 = bp[:, 0] + bp[:, 2] / 2;  py2 = bp[:, 1] + bp[:, 3] / 2
    ix1 = tf.maximum(tx1, px1);      iy1 = tf.maximum(ty1, py1)
    ix2 = tf.minimum(tx2, px2);      iy2 = tf.minimum(ty2, py2)
    inter = tf.maximum(0., ix2 - ix1) * tf.maximum(0., iy2 - iy1)
    union = (tx2 - tx1) * (ty2 - ty1) + (px2 - px1) * (py2 - py1) - inter
    return inter / (union + 1e-7)
 
 
def combined_loss(yb_t, yl_t, yc_t, yw_t, yb_p, yl_p, yc_p):
    mask      = yc_t[:, 0]
    eff_w     = mask * yw_t
    sum_eff_w = tf.reduce_sum(eff_w) + 1e-7
    n_pos     = tf.reduce_sum(mask)  + 1e-7
 
    loss_conf = tf.reduce_mean(
        tf.keras.losses.binary_crossentropy(yc_t, yc_p)
    )
 
    iou_vals = _iou_per_sample(yb_t, yb_p)
    loss_iou = 1.0 - tf.reduce_sum(iou_vals * eff_w) / sum_eff_w
    l1_per   = tf.reduce_mean(tf.abs(yb_t - yb_p), axis=1)
    loss_l1  = tf.reduce_sum(l1_per * eff_w) / sum_eff_w
    loss_box = loss_iou + loss_l1
 
    lmk_mse  = tf.reduce_mean(tf.square(yl_t - yl_p), axis=1)
    loss_lmk = tf.reduce_sum(lmk_mse * mask) / n_pos
 
    return 1.0 * loss_conf + 2.0 * loss_box + 0.5 * loss_lmk
 
# ── 5. Augmentation ───────────────────────────────────────────────────────────
 
def rotate_image_and_box(img, cx, cy, w, h, angle_deg):
    """
    Rotates the image by angle_deg and updates the bounding box centre.
    Rotation is around the image centre.
    The box size (w, h) stays the same — only centre position changes.
    Landmark rotation is skipped for simplicity (pseudo-landmarks are
    regenerated from the box anyway).
    """
    H, W    = img.shape[:2]
    M       = cv2.getRotationMatrix2D((W / 2, H / 2), angle_deg, 1.0)
    rotated = cv2.warpAffine(img, M, (W, H),
                             flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_REFLECT_101)
 
    # Transform box centre through the same rotation matrix
    cx_px = cx * W;  cy_px = cy * H
    new_cx_px = M[0, 0] * cx_px + M[0, 1] * cy_px + M[0, 2]
    new_cy_px = M[1, 0] * cx_px + M[1, 1] * cy_px + M[1, 2]
    new_cx = float(np.clip(new_cx_px / W, 0.0, 1.0))
    new_cy = float(np.clip(new_cy_px / H, 0.0, 1.0))
 
    return rotated, new_cx, new_cy
 
 
def zoom_crop(img, cx, cy, w, h, zoom_factor):
    """
    Simulates the worker being closer (zoom in) or further (zoom out).
    Crops a central region of the image and resizes back to 128x128.
    Box coordinates are adjusted to match the new crop.
    zoom_factor > 1.0 = zoom in (face appears larger)
    zoom_factor < 1.0 = zoom out (face appears smaller)
    """
    H, W = img.shape[:2]
 
    # Crop region size in pixels
    crop_w = int(W / zoom_factor)
    crop_h = int(H / zoom_factor)
 
    # Centre the crop around the face centre with small random offset
    offset_x = np.random.randint(-10, 10)
    offset_y = np.random.randint(-10, 10)
    x1 = int(np.clip(cx * W - crop_w / 2 + offset_x, 0, W - crop_w))
    y1 = int(np.clip(cy * H - crop_h / 2 + offset_y, 0, H - crop_h))
    x2 = x1 + crop_w
    y2 = y1 + crop_h
 
    cropped   = img[y1:y2, x1:x2]
    resized   = cv2.resize(cropped, (W, H), interpolation=cv2.INTER_LINEAR)
 
    # Adjust box coordinates relative to the new crop
    new_cx = float(np.clip((cx * W - x1) / crop_w, 0.05, 0.95))
    new_cy = float(np.clip((cy * H - y1) / crop_h, 0.05, 0.95))
    new_w  = float(np.clip(w * W / crop_w,         0.05, 0.95))
    new_h  = float(np.clip(h * H / crop_h,         0.05, 0.95))
 
    return resized, new_cx, new_cy, new_w, new_h
 
 
import cv2   # needed for rotate and zoom — import here to keep top clean
 
def augment_sample(img, box, lmk, conf, bweight):
    """
    Applies augmentation to a single sample.
    The type and intensity of augmentation depends on box weight:
 
    ALL samples:
      - Horizontal flip (50% chance)
      - Brightness shift
      - Contrast shift
 
    Large/medium face samples only (bweight >= 0.2):
      - Random rotation up to ±15 degrees   (worker tilts phone)
      - Random zoom crop                     (worker at different distances)
      - HSV colour shift                     (different skin tones, lighting)
      - Salt and pepper noise                (dusty camera lens on site)
    """
    cx, cy, w, h = box
    pts = lmk.reshape(5, 2).copy()
 
    # ── Horizontal flip (all samples) ────────────────────────────────────────
    if np.random.random() > 0.5:
        img       = img[:, ::-1, :]
        cx        = 1.0 - cx
        pts[:, 0] = 1.0 - pts[:, 0]
        pts[[0, 1]] = pts[[1, 0]]   # swap left/right eye
        pts[[3, 4]] = pts[[4, 3]]   # swap left/right mouth
 
    # ── Brightness (all samples) ──────────────────────────────────────────────
    img = np.clip(img * np.random.uniform(0.5, 1.5), 0.0, 1.0)
 
    # ── Contrast (all samples) ────────────────────────────────────────────────
    mean = np.mean(img)
    img  = np.clip((img - mean) * np.random.uniform(0.7, 1.3) + mean, 0.0, 1.0)
 
    # ── Large/medium face augmentations ───────────────────────────────────────
    if bweight >= 0.2:
 
        # Random rotation ±15 degrees (simulates tilted phone)
        if np.random.random() > 0.5:
            angle   = np.random.uniform(-15, 15)
            img_uint8 = (img * 255).astype(np.uint8)
            img_rot, cx, cy = rotate_image_and_box(img_uint8, cx, cy, w, h, angle)
            img = img_rot.astype(np.float32) / 255.0
            # Recompute landmarks from updated box (pseudo-landmark approach)
            from preprocess import box_to_landmarks
            pts = np.array(box_to_landmarks(cx, cy, w, h),
                           dtype=np.float32).reshape(5, 2)
 
        # Random zoom (simulates different phone distances)
        if np.random.random() > 0.5:
            zoom = np.random.uniform(0.75, 1.40)
            img_uint8 = (img * 255).astype(np.uint8)
            img_z, cx, cy, w, h = zoom_crop(img_uint8, cx, cy, w, h, zoom)
            img = img_z.astype(np.float32) / 255.0
            from preprocess import box_to_landmarks
            pts = np.array(box_to_landmarks(cx, cy, w, h),
                           dtype=np.float32).reshape(5, 2)
 
        # HSV colour shift (simulates different skin tones and outdoor lighting)
        if np.random.random() > 0.5:
            img_uint8 = (img * 255).astype(np.uint8)
            hsv = cv2.cvtColor(img_uint8, cv2.COLOR_RGB2HSV).astype(np.float32)
            hsv[:, :, 0] = np.clip(hsv[:, :, 0] + np.random.uniform(-15, 15), 0, 179)
            hsv[:, :, 1] = np.clip(hsv[:, :, 1] * np.random.uniform(0.7, 1.3), 0, 255)
            hsv[:, :, 2] = np.clip(hsv[:, :, 2] * np.random.uniform(0.6, 1.4), 0, 255)
            img = cv2.cvtColor(hsv.astype(np.uint8),
                               cv2.COLOR_HSV2RGB).astype(np.float32) / 255.0
 
        # Salt and pepper noise (simulates dusty/dirty camera lens on site)
        if np.random.random() > 0.7:
            noise_mask = np.random.random(img.shape[:2])
            img[noise_mask < 0.01] = 0.0   # pepper
            img[noise_mask > 0.99] = 1.0   # salt
 
    return (img,
            np.array([cx, cy, w, h], dtype=np.float32),
            pts.flatten().astype(np.float32),
            conf)
 
 
def augment_batch(imgs, boxes, lmks, confs, bweights):
    out_i, out_b, out_l, out_c = [], [], [], []
    for img, box, lmk, conf, bw in zip(imgs, boxes, lmks, confs, bweights):
        i, b, l, c = augment_sample(img, box, lmk, conf, bw)
        out_i.append(i); out_b.append(b)
        out_l.append(l); out_c.append(c)
    return (np.array(out_i, dtype=np.float32),
            np.array(out_b, dtype=np.float32),
            np.array(out_l, dtype=np.float32),
            np.array(out_c, dtype=np.float32))
 
# ── 6. Build model and optimiser ──────────────────────────────────────────────
 
model     = build_face_detection_model()
optimizer = tf.keras.optimizers.Adam(learning_rate=1e-3)
 
@tf.function
def train_step(xi, bi, li, ci, wi):
    with tf.GradientTape() as tape:
        bp, lp, cp = model(xi, training=True)
        loss = combined_loss(bi, li, ci, wi, bp, lp, cp)
    grads = tape.gradient(loss, model.trainable_variables)
    optimizer.apply_gradients(zip(grads, model.trainable_variables))
    return loss
 
@tf.function
def val_step(xi, bi, li, ci, wi):
    bp, lp, cp = model(xi, training=False)
    return combined_loss(bi, li, ci, wi, bp, lp, cp)
 
# ── 7. Training loop ──────────────────────────────────────────────────────────
 
BATCH_SIZE = 32
EPOCHS     = 60
PATIENCE   = 15
 
best_val_loss  = float('inf')
patience_count = 0
history        = {'train': [], 'val': []}
 
print("Starting training...")
print("Watch val loss: it should decrease over the first ~10 epochs.\n")
 
for epoch in range(EPOCHS):
    # Shuffle the oversampled index — large faces appear 3x but in
    # random positions throughout the epoch, not in a block
    perm = np.random.permutation(oversampled_idx)
 
    tr_losses = []
    for s in range(0, len(perm), BATCH_SIZE):
        batch_idx = perm[s:s + BATCH_SIZE]
        xb = X_tr[batch_idx];   bb = yb_tr[batch_idx]
        lb = yl_tr[batch_idx];  cb = yc_tr[batch_idx]
        wb = yw_tr[batch_idx]
 
        xb, bb, lb, cb = augment_batch(xb, bb, lb, cb, wb)
 
        loss = train_step(
            tf.constant(xb), tf.constant(bb),
            tf.constant(lb), tf.constant(cb),
            tf.constant(wb)
        )
        tr_losses.append(float(loss))
 
    # Validation — no augmentation, no oversampling
    va_losses = []
    for s in range(0, len(X_va), BATCH_SIZE):
        loss = val_step(
            tf.constant(X_va[s:s + BATCH_SIZE]),
            tf.constant(yb_va[s:s + BATCH_SIZE]),
            tf.constant(yl_va[s:s + BATCH_SIZE]),
            tf.constant(yc_va[s:s + BATCH_SIZE]),
            tf.constant(yw_va[s:s + BATCH_SIZE])
        )
        va_losses.append(float(loss))
 
    tr_loss = float(np.mean(tr_losses))
    va_loss = float(np.mean(va_losses))
    history['train'].append(tr_loss)
    history['val'].append(va_loss)
 
    print(f"Epoch {epoch+1:3d}/{EPOCHS}  train {tr_loss:.4f}  val {va_loss:.4f}", end="")
 
    if va_loss < best_val_loss:
        best_val_loss  = va_loss
        patience_count = 0
        model.save("best_model.keras")
        print("  ✓ saved")
    else:
        patience_count += 1
        print()
 
    if patience_count == PATIENCE // 2:
        cur_lr = float(optimizer.learning_rate)
        optimizer.learning_rate.assign(cur_lr * 0.5)
        print(f"  down learning rate to {cur_lr * 0.5:.2e}")
 
    if patience_count >= PATIENCE:
        print("Early stopping triggered.")
        break
 
# ── 8. Training curves ────────────────────────────────────────────────────────
 
plt.figure(figsize=(10, 4))
plt.plot(history['train'], label='Training loss')
plt.plot(history['val'],   label='Validation loss')
plt.xlabel('Epoch')
plt.ylabel('Combined loss')
plt.title('Training progress')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig('training_curves.png')
plt.show()
 
print(f"\nTraining complete.")
print(f"Best validation loss : {best_val_loss:.4f}")
print(f"Model saved to       : best_model.keras")
 