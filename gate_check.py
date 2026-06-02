"""
gate_check.py — Post-Processing Gate Checker
NHAI Hackathon · BlazeFace-inspired Face Detector

This runs AFTER the face detection model outputs its 3 predictions.
It decides whether the frame is usable or the worker needs to retake.

Use this in Python for testing.
Your React Native teammate implements the same logic in JavaScript.

The three gates run in order. The first one that fails stops the pipeline
and returns a user-friendly message telling the worker what to fix.
"""


def check_frame_quality(confidence, cx, cy, w, h,
                         conf_threshold=0.50,
                         min_box_area=0.10,
                         max_centre_offset=0.25):
    """
    Runs three quality gates on the model's output for a single frame.

    Parameters
    ----------
    confidence : float
        Output of confidence_output head. Range [0, 1].
    cx, cy : float
        Centre of predicted bounding box. Range [0, 1].
    w, h : float
        Width and height of predicted bounding box. Range [0, 1].

    conf_threshold : float
        Minimum confidence to consider a face present. Default 0.5.

    min_box_area : float
        Minimum box area (w × h) to consider the face large enough.
        0.10 means the face must occupy at least 10% of the frame.
        At 128×128 input, 10% ≈ a face region of ~41×41 pixels — 
        roughly what you get when a person holds a phone at arm's length.
        Default 0.10.

    max_centre_offset : float
        Maximum allowed distance of box centre from image centre (0.5, 0.5).
        0.25 means the face must be within the middle 50% of the frame.
        Default 0.25.

    Returns
    -------
    (passed: bool, message: str)
        passed  — True if all gates pass, False if any gate fails.
        message — Empty string if passed. User-facing instruction if failed.
    """

    # ── Gate 1: Is a face present at all? ────────────────────────────────────
    if confidence < conf_threshold:
        return False, "No face detected. Please face the camera directly."

    # ── Gate 2: Is the face large enough? ────────────────────────────────────
    box_area = w * h
    if box_area < min_box_area:
        return False, "Too far away. Please move closer to the camera."

    # ── Gate 3: Is the face roughly centred? ─────────────────────────────────
    offset_x = abs(cx - 0.5)
    offset_y = abs(cy - 0.5)
    if offset_x > max_centre_offset or offset_y > max_centre_offset:
        return False, "Face not centred. Please align your face with the camera."

    # ── All gates passed ──────────────────────────────────────────────────────
    return True, ""


# ── Example usage and self-test ───────────────────────────────────────────────

if __name__ == "__main__":

    test_cases = [
        # (confidence, cx,   cy,   w,    h,    expected_pass, description)
        (0.95,        0.50, 0.50, 0.45, 0.50, True,  "Perfect — centred, large, confident"),
        (0.30,        0.50, 0.50, 0.45, 0.50, False, "Gate 1 fail — low confidence, no face"),
        (0.92,        0.50, 0.50, 0.08, 0.09, False, "Gate 2 fail — face too small/far"),
        (0.88,        0.85, 0.50, 0.40, 0.45, False, "Gate 3 fail — face too far right"),
        (0.91,        0.50, 0.85, 0.40, 0.35, False, "Gate 3 fail — face too low"),
        (0.78,        0.55, 0.48, 0.35, 0.40, True,  "Slightly off-centre but within tolerance"),
    ]

    print("Gate checker self-test\n")
    print(f"{'Description':<50}  {'Expected':<8}  {'Got':<8}  {'Message'}")
    print("-" * 100)

    all_passed = True
    for conf, cx, cy, w, h, expected, desc in test_cases:
        passed, message = check_frame_quality(conf, cx, cy, w, h)
        match = "✓" if passed == expected else "✗ MISMATCH"
        if passed != expected:
            all_passed = False
        msg_short = message if message else "(proceed to liveness)"
        print(f"{desc:<50}  {str(expected):<8}  {str(passed):<8}  {msg_short}")

    print()
    if all_passed:
        print("All test cases passed.")
    else:
        print("Some test cases did not match expected output — check thresholds.")

    print("""
Pipeline decision flow
──────────────────────
Camera frame
    ↓
Face detection model  →  confidence, cx, cy, w, h
    ↓
check_frame_quality()
    ↓ passed=False        ↓ passed=True
Show message          Crop face to 112×112
Ask worker to retake      ↓
                      Liveness detection
                          ↓
                      Face recognition
                          ↓
                      Mark attendance
""")
