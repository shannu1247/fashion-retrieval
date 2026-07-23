"""
attribute_extractor.py
-----------------------
Region proposal + per-region color extraction for fashion images.

HOW IT WORKS:
  1. Uses OpenCV's Haar cascade face detector to locate the person
  2. Anchors upper/lower garment bounding boxes relative to the face
  3. Falls back to centered-box heuristics if no face is detected
  4. Extracts the dominant color name from any given image region

WHY FACE-ANCHORED:
  Real-world fashion photos vary wildly in framing — runway shots,
  street photography, studio portraits. A fixed center crop fails on
  most of these. Face detection gives us a reliable anchor point that
  works across shot types, letting us derive body regions relative to
  the detected head position.

PRODUCTION UPGRADE:
  Replace propose_regions() with a trained garment detector/segmenter
  (Fashionpedia Mask R-CNN, DETR, or SAM) for pixel-level garment masks
  instead of axis-aligned boxes. This is the highest-leverage upgrade
  for precision.
"""

from __future__ import annotations
from PIL import Image
import numpy as np
import colorsys
import cv2

# ── Color name mapping (12 hue buckets) ──────────────────────────────
COLOR_NAMES = {
    0: "red",     1: "orange",  2: "yellow",      3: "yellow_green",
    4: "green",   5: "teal",    6: "cyan",         7: "sky_blue",
    8: "blue",    9: "purple",  10: "magenta",     11: "pink",
}

# Pre-load the face cascade (ships with OpenCV, no download needed)
_face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)


MIN_BOX_SIZE = 10  # minimum width/height for any region crop


def _clamp_box(l, t, r, b, img_w, img_h):
    """Ensure a bounding box has at least MIN_BOX_SIZE in each dimension."""
    l = max(0, min(l, img_w - MIN_BOX_SIZE))
    t = max(0, min(t, img_h - MIN_BOX_SIZE))
    r = max(l + MIN_BOX_SIZE, min(r, img_w))
    b = max(t + MIN_BOX_SIZE, min(b, img_h))
    return (l, t, r, b)


def _fallback_regions(w, h):
    """Fixed centered boxes when face detection fails."""
    return {
        "upper_garment": (int(w * 0.28), int(h * 0.20), int(w * 0.72), int(h * 0.55)),
        "lower_garment": (int(w * 0.28), int(h * 0.55), int(w * 0.72), int(h * 0.85)),
        "full_frame":    (0, 0, w, h),
    }


def propose_regions(image_path: str) -> dict:
    """
    Propose garment regions (upper, lower, full) for a fashion image.

    Uses face detection to anchor body position. Returns dict of
    region_name -> (left, top, right, bottom) bounding boxes.
    """
    pil_img = Image.open(image_path)
    w, h = pil_img.size

    img_cv = cv2.imread(image_path)
    if img_cv is None:
        return _fallback_regions(w, h)

    gray = cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY)
    faces = _face_cascade.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(24, 24)
    )

    if len(faces) == 0:
        return _fallback_regions(w, h)

    # Use the largest detected face as the primary subject
    fx, fy, fw, fh = max(faces, key=lambda f: f[2] * f[3])
    cx = fx + fw / 2.0
    body_top = fy + fh * 1.05            # torso starts just below chin
    body_half_width = fw * 1.7
    left = max(0, cx - body_half_width)
    right = min(w, cx + body_half_width)
    upper_bottom = min(h, body_top + fh * 2.3)
    lower_bottom = min(h, upper_bottom + fh * 2.6)

    return {
        "upper_garment": _clamp_box(int(left), int(body_top), int(right), int(upper_bottom), w, h),
        "lower_garment": _clamp_box(int(left), int(upper_bottom), int(right), int(lower_bottom), w, h),
        "full_frame":    (0, 0, w, h),
    }


def dominant_color_name(image_path: str, box) -> str:
    """
    Determine the dominant color name for an image region.

    Converts the cropped region to HSV, checks if pixels are chromatic
    (saturated) or neutral, and returns a human-readable color name.
    """
    img = Image.open(image_path).convert("RGB").crop(box).resize((16, 16))
    pix = np.array(img).reshape(-1, 3) / 255.0
    hsv = np.array([colorsys.rgb_to_hsv(*p) for p in pix])

    sat, val = hsv[:, 1], hsv[:, 2]
    colored = hsv[sat > 0.18]

    if len(colored) < 3:
        # Not enough chromatic pixels → classify as neutral
        avg_val = val.mean()
        if avg_val > 0.85:
            return "white"
        if avg_val < 0.25:
            return "black"
        return "gray"

    # Map median hue to named color
    hue = np.median(colored[:, 0])
    return COLOR_NAMES[int(hue * 12) % 12]
