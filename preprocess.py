"""
preprocess.py — Data Preprocessing
NHAI Hackathon · BlazeFace-inspired Face Detector

Produces 5 .npy files:
  X_train.npy      images,      (N, 128, 128, 3), float32, values [0,1]
  y_box.npy        boxes,       (N, 4),            float32, [cx,cy,w,h] in [0,1]
  y_lmk.npy        landmarks,   (N, 10),           float32, [x,y]x5 in [0,1]
  y_conf.npy       confidence,  (N, 1),            float32, 1.0=face 0.0=no face
  y_bweight.npy    box weights, (N,),              float32, 1.0=large face 0.1=tiny face

What is box weight?
  Every sample still trains the model — no data is thrown away.
  But large close-up faces (like a worker holding a phone to their face)
  contribute MORE to teaching the model WHERE the box goes.
  Tiny distant crowd faces contribute LESS to box learning but still help
  the confidence head learn that a face is present.

  Formula: box_weight = clip(face_area / 0.25, 0.1, 1.0)
    Face = 40% of image  ->  weight = 1.0  (full influence)
    Face = 15% of image  ->  weight = 0.6  (moderate influence)
    Face =  3% of image  ->  weight = 0.1  (minimal influence)
"""

import os
import cv2
import numpy as np
from tqdm import tqdm

INPUT_SIZE = 128

# Relative positions of 5 landmarks inside the face bounding box.
# Order: left eye, right eye, nose tip, left mouth corner, right mouth corner.
# "left/right" are from the subject's perspective (mirrored in image space).
LANDMARK_PROPORTIONS = [
    (0.30, 0.36),   # left eye
    (0.70, 0.36),   # right eye
    (0.50, 0.55),   # nose tip
    (0.30, 0.74),   # left mouth corner
    (0.70, 0.74),   # right mouth corner
]


def parse_annotations(annotation_file):
    """
    Reads the WIDER FACE annotation file.
    Returns a list of (image_relative_path, [[x,y,w,h], ...]) tuples.
    Only images with at least one valid (non-tiny) face are returned.
    """
    samples = []
    with open(annotation_file, 'r') as f:
        lines = f.readlines()

    i = 0
    while i < len(lines):
        img_path = lines[i].strip()
        i += 1
        num_faces = int(lines[i].strip())
        i += 1
        boxes = []
        for _ in range(max(num_faces, 1)):
            parts = lines[i].strip().split()
            i += 1
            if num_faces > 0:
                x, y, w, h = int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3])
                if w > 10 and h > 10:
                    boxes.append([x, y, w, h])
        if boxes:
            samples.append((img_path, boxes))

    return samples


def box_to_landmarks(cx, cy, w, h):
    """
    Compute 5 pseudo-landmark positions from a normalised bounding box.
    Returns a flat list of 10 floats: [lx,ly, rx,ry, nx,ny, lmx,lmy, rmx,rmy].
    All values clipped to [0, 1].
    """
    pts = []
    for px, py in LANDMARK_PROPORTIONS:
        lx = cx - w / 2 + px * w
        ly = cy - h / 2 + py * h
        pts.extend([float(np.clip(lx, 0.0, 1.0)),
                    float(np.clip(ly, 0.0, 1.0))])
    return pts


def load_positive_sample(image_dir, img_path, pixel_boxes):
    """
    Load one image that contains a face.
    Returns (image, box, landmarks, confidence, box_weight) or None if load fails.

    box_weight scales how much this sample influences box regression learning:
      Large face (fills frame)  -> weight close to 1.0
      Tiny distant face         -> weight close to 0.1
    All samples still train the confidence head regardless of weight.
    """
    img = cv2.imread(os.path.join(image_dir, img_path))
    if img is None:
        return None

    H, W = img.shape[:2]
    bx, by, bw, bh = max(pixel_boxes, key=lambda b: b[2] * b[3])

    cx = float(np.clip((bx + bw / 2) / W, 0.0, 1.0))
    cy = float(np.clip((by + bh / 2) / H, 0.0, 1.0))
    nw = float(np.clip(bw / W,            0.0, 1.0))
    nh = float(np.clip(bh / H,            0.0, 1.0))

    # Box weight: face area relative to image, scaled so 25%+ area = full weight.
    # Clamped to [0.1, 1.0] so tiny faces still contribute minimally.
    box_weight = float(np.clip((nw * nh) / 0.25, 0.1, 1.0))

    img_out = cv2.cvtColor(
        cv2.resize(img, (INPUT_SIZE, INPUT_SIZE)), cv2.COLOR_BGR2RGB
    ).astype(np.float32) / 255.0

    return (img_out,
            np.array([cx, cy, nw, nh], dtype=np.float32),
            np.array(box_to_landmarks(cx, cy, nw, nh), dtype=np.float32),
            np.float32(1.0),
            np.float32(box_weight))


def try_negative_sample(image_dir, img_path, pixel_boxes):
    """
    Attempt to crop a face-free region from the same image.
    Negative samples teach the model to output confidence=0 on empty frames.
    Box weight is 0.0 for negatives — box loss is masked out on negatives anyway.
    Returns (image, zeros_box, zeros_lmk, confidence=0.0, box_weight=0.0) or None.
    """
    img = cv2.imread(os.path.join(image_dir, img_path))
    if img is None:
        return None

    H, W = img.shape[:2]

    for _ in range(15):
        cw = np.random.randint(max(48, W // 4), max(49, W // 2))
        ch = np.random.randint(max(48, H // 4), max(49, H // 2))
        x1 = np.random.randint(0, max(1, W - cw))
        y1 = np.random.randint(0, max(1, H - ch))
        x2, y2 = x1 + cw, y1 + ch

        overlaps = any(
            max(x1, bx) < min(x2, bx + bw) and max(y1, by) < min(y2, by + bh)
            for bx, by, bw, bh in pixel_boxes
        )
        if overlaps:
            continue

        crop = cv2.cvtColor(
            cv2.resize(img[y1:y2, x1:x2], (INPUT_SIZE, INPUT_SIZE)),
            cv2.COLOR_BGR2RGB
        ).astype(np.float32) / 255.0

        return (crop,
                np.zeros(4,  dtype=np.float32),
                np.zeros(10, dtype=np.float32),
                np.float32(0.0),
                np.float32(0.0))

    return None


def build_dataset(annotation_file, image_dir, max_samples=20000, neg_ratio=0.25):
    """
    Build the complete dataset from a WIDER FACE annotation file.
    Returns (images, boxes, landmarks, confidences, box_weights).
    """
    print("Parsing annotations...")
    samples = parse_annotations(annotation_file)[:max_samples]
    print(f"Processing {len(samples)} images...")

    imgs, boxes, lmks, confs, bweights = [], [], [], [], []

    for img_path, pixel_boxes in tqdm(samples):
        result = load_positive_sample(image_dir, img_path, pixel_boxes)
        if result:
            img, box, lmk, conf, bw = result
            imgs.append(img);    boxes.append(box)
            lmks.append(lmk);   confs.append(conf)
            bweights.append(bw)

            if np.random.random() < neg_ratio:
                neg = try_negative_sample(image_dir, img_path, pixel_boxes)
                if neg:
                    ni, nb, nl, nc, nw_ = neg
                    imgs.append(ni);   boxes.append(nb)
                    lmks.append(nl);   confs.append(nc)
                    bweights.append(nw_)

    n_pos = sum(1 for c in confs if c > 0.5)
    n_neg = len(confs) - n_pos
    print(f"Dataset ready: {len(imgs)} samples  ({n_pos} positive, {n_neg} negative)")

    bw_arr = np.array(bweights, dtype=np.float32)
    pos_weights = bw_arr[bw_arr > 0]
    print(f"Box weights   mean={pos_weights.mean():.3f}  "
          f"min={pos_weights.min():.3f}  max={pos_weights.max():.3f}")
    print(f"  (1.0 = large close-up face, 0.1 = tiny distant face)")

    return (np.array(imgs,  dtype=np.float32),
            np.array(boxes, dtype=np.float32),
            np.array(lmks,  dtype=np.float32),
            np.array(confs, dtype=np.float32).reshape(-1, 1),
            bw_arr)


if __name__ == "__main__":
    TRAIN_ANN = "wider_face_split/wider_face_train_bbx_gt.txt"
    TRAIN_IMG = "WIDER_train/images"

    X, y_box, y_lmk, y_conf, y_bweight = build_dataset(
        TRAIN_ANN, TRAIN_IMG, max_samples=20000
    )

    np.save("X_train.npy",   X)
    np.save("y_box.npy",     y_box)
    np.save("y_lmk.npy",     y_lmk)
    np.save("y_conf.npy",    y_conf)
    np.save("y_bweight.npy", y_bweight)

    print(f"\nSaved:")
    print(f"  X_train.npy    {X.shape}")
    print(f"  y_box.npy      {y_box.shape}")
    print(f"  y_lmk.npy      {y_lmk.shape}")
    print(f"  y_conf.npy     {y_conf.shape}")
    print(f"  y_bweight.npy  {y_bweight.shape}")
