"""
model.py — Face Detection Model
NHAI Hackathon · BlazeFace-inspired CNN

3 output heads:
  1. box_output        → [cx, cy, w, h]         4 numbers
  2. landmark_output   → [x,y] × 5 points       10 numbers
  3. confidence_output → face present? (0 or 1)  1 number
"""

import tensorflow as tf
from keras import layers, Model


def depthwise_separable_block(x, filters, stride=1):
    """
    The core building block — does the same job as a standard convolution
    but 8-9x cheaper.

    How it works:
      Step 1 (depthwise):  applies one filter per colour channel separately
      Step 2 (pointwise):  mixes the channels together using 1×1 filters

    Think of it as: first look at each colour independently, then combine.
    """
    # Step 1 — depthwise convolution
    x = layers.DepthwiseConv2D(
        kernel_size=3,
        strides=stride,
        padding='same',
        use_bias=False
    )(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)

    # Step 2 — pointwise convolution (1×1)
    x = layers.Conv2D(
        filters=filters,
        kernel_size=1,
        strides=1,
        padding='same',
        use_bias=False
    )(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)

    return x


def build_face_detection_model(input_size=128):
    """
    Builds the complete face detection model.

    Input shape:  (batch, 128, 128, 3)
    Output:
      box_output        → (batch, 4)   — [cx, cy, w, h], all in [0, 1]
      landmark_output   → (batch, 10)  — [lx,ly, rx,ry, nx,ny, lmx,lmy, rmx,rmy], all in [0, 1]
      confidence_output → (batch, 1)   — probability face is present, in [0, 1]
    """
    inputs = layers.Input(shape=(input_size, input_size, 3), name="image_input")

    # ── BACKBONE ──────────────────────────────────────────────────────────────
    # Each block reduces spatial size while increasing depth (number of features learned).
    # After the backbone, the model has a compact summary of "what it sees".

    # Initial standard conv — learns basic edges, colours, gradients
    x = layers.Conv2D(16, kernel_size=3, strides=2, padding='same', use_bias=False)(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    # Spatial size: 128×128 → 64×64. Channels: 3 → 16.

    x = depthwise_separable_block(x, filters=32, stride=1)
    # 64×64×32 — learns simple textures

    x = depthwise_separable_block(x, filters=64, stride=2)
    # 32×32×64 — learns face parts (eye-like regions, nose-like regions)

    x = depthwise_separable_block(x, filters=64, stride=1)
    # 32×32×64 — refines features

    x = depthwise_separable_block(x, filters=128, stride=2)
    # 16×16×128 — learns facial structure

    x = depthwise_separable_block(x, filters=128, stride=1)
    # 16×16×128 — refines

    x = depthwise_separable_block(x, filters=128, stride=2)
    # 8×8×128 — highly compressed representation

    # ── POOLING ───────────────────────────────────────────────────────────────
    # GlobalAveragePooling collapses the 8×8 grid into a single vector of 128 numbers.
    # It averages each of the 128 feature maps across all 64 spatial positions.
    # Think of it as: "for each feature, what was the average activation across the image?"
    x = layers.GlobalAveragePooling2D()(x)
    # Shape: 128 numbers

    # ── SHARED DENSE LAYER ────────────────────────────────────────────────────
    # This layer processes the 128-number summary into a richer 256-number representation
    # that all three output heads will share and branch from.
    x = layers.Dense(256, activation='relu')(x)
    x = layers.Dropout(0.3)(x)
    # Dropout: randomly zeroes 30% of neurons during training.
    # This forces the model not to rely on any single neuron — makes it more robust.
    # During inference (real use), dropout is automatically turned OFF.

    # ── OUTPUT HEAD 1: BOUNDING BOX ───────────────────────────────────────────
    # Predicts where the face is as [center_x, center_y, width, height].
    # All values are normalised to [0, 1] relative to the image dimensions.
    # sigmoid activation ensures output stays in [0, 1].
    box_output = layers.Dense(4, activation='sigmoid', name="box_output")(x)

    # ── OUTPUT HEAD 2: LANDMARKS ──────────────────────────────────────────────
    # Predicts 5 facial keypoints: left eye, right eye, nose, left mouth, right mouth.
    # Output is 10 numbers: [x1,y1, x2,y2, x3,y3, x4,y4, x5,y5].
    # These landmarks are used by the face recognition model to align the face
    # before generating the embedding — critical for recognition accuracy.
    # NOTE: Labels for this head are generated as pseudo-landmarks from bounding
    # boxes using average human face proportions (see preprocess.py).
    landmark_output = layers.Dense(10, activation='sigmoid', name="landmark_output")(x)

    # ── OUTPUT HEAD 3: CONFIDENCE ─────────────────────────────────────────────
    # Predicts whether a face is present at all: 1.0 = face, 0.0 = no face.
    # Without this, the model always predicts a box even for empty frames.
    # In the app: if confidence < 0.5, stop the pipeline immediately.
    confidence_output = layers.Dense(1, activation='sigmoid', name="confidence_output")(x)

    model = Model(
        inputs=inputs,
        outputs=[box_output, landmark_output, confidence_output],
        name="face_detector"
    )
    return model


if __name__ == "__main__":
    model = build_face_detection_model()
    model.summary()

    total_params = model.count_params()
    print(f"\nTotal parameters:          {total_params:,}")
    print(f"Size before quantization:  {total_params * 4 / 1024 / 1024:.2f} MB")
    print(f"Expected after INT8 quant: ~{total_params * 1 / 1024 / 1024:.2f} MB")
    print("\nOutput shapes:")
    for output in model.outputs:
        print(f"  {output.name}: {output.shape}")
