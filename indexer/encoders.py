"""
encoders.py
-----------
Pluggable image/text encoders for the Fashion Retrieval System.

Two implementations behind a common BaseEncoder interface:

1. CLIPEncoder (PRODUCTION — default)
   Wraps OpenAI's CLIP via the `open_clip` library. Maps images and text
   into a shared embedding space (512-dim for ViT-B-32) where cosine
   similarity measures semantic relatedness. This is what gives the system
   real understanding of garment types, colors, environments, etc.

   Model: ViT-B-32, pretrained on LAION-2B (general purpose).
   For even better fashion results, swap in FashionCLIP:
       CLIPEncoder(model_name="ViT-B-32", pretrained="patrickjohncyh/fashion-clip")

2. LocalDeterministicEncoder (FALLBACK — offline/no-GPU)
   A network-free stand-in that uses color histograms (HSV) to produce
   comparable embeddings. It only understands color, not semantics.
   Automatically used if CLIP import fails.

Both encoders implement:
    encode_image(path)                    -> np.ndarray[D]
    encode_image_regions(path, boxes)     -> np.ndarray[N, D]
    encode_text(text)                     -> np.ndarray[D]
"""

from __future__ import annotations
import numpy as np
from PIL import Image
import colorsys

# Embedding dimension for the fallback encoder
_LOCAL_DIM = 64


# ═══════════════════════════════════════════════════════════════════════
# Base Interface
# ═══════════════════════════════════════════════════════════════════════

class BaseEncoder:
    """Common interface that both encoders implement."""
    dim: int = _LOCAL_DIM

    def encode_image(self, path: str) -> np.ndarray:
        raise NotImplementedError

    def encode_text(self, text: str) -> np.ndarray:
        raise NotImplementedError

    def encode_image_regions(self, path: str, boxes: list[tuple[int, int, int, int]]) -> np.ndarray:
        raise NotImplementedError


# ═══════════════════════════════════════════════════════════════════════
# Production Encoder: CLIP (OpenCLIP)
# ═══════════════════════════════════════════════════════════════════════

class CLIPEncoder(BaseEncoder):
    """
    Production encoder using OpenCLIP.

    Requires: pip install open_clip_torch torch
    Downloads model weights on first use (~350 MB for ViT-B-32).

    Args:
        model_name:  OpenCLIP model architecture (default: "ViT-B-32")
        pretrained:  Pretrained checkpoint name (default: "laion2b_s34b_b79k")
        device:      "cpu" or "cuda" for GPU acceleration
    """

    def __init__(self, model_name="ViT-B-32", pretrained="laion2b_s34b_b79k", device=None):
        import open_clip
        import torch

        self.torch = torch
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        print(f"[CLIPEncoder] Loading {model_name} ({pretrained}) on {device}...")
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained
        )
        self.tokenizer = open_clip.get_tokenizer(model_name)
        self.model.eval().to(device)
        self.device = device
        self.dim = self.model.visual.output_dim
        print(f"[CLIPEncoder] Ready. Embedding dim = {self.dim}")

    def encode_image(self, path: str) -> np.ndarray:
        """Encode a full image into a normalized embedding vector."""
        img = self.preprocess(Image.open(path).convert("RGB")).unsqueeze(0).to(self.device)
        with self.torch.no_grad():
            feat = self.model.encode_image(img)
            feat /= feat.norm(dim=-1, keepdim=True)
        return feat.cpu().numpy()[0]

    def encode_text(self, text: str) -> np.ndarray:
        """Encode a text string into a normalized embedding vector."""
        tok = self.tokenizer([text]).to(self.device)
        with self.torch.no_grad():
            feat = self.model.encode_text(tok)
            feat /= feat.norm(dim=-1, keepdim=True)
        return feat.cpu().numpy()[0]

    def encode_image_regions(self, path: str, boxes) -> np.ndarray:
        """Encode cropped regions of an image into embedding vectors."""
        img = Image.open(path).convert("RGB")
        feats = []
        for box in boxes:
            # Skip degenerate boxes (zero width or height)
            if box[2] <= box[0] or box[3] <= box[1]:
                continue
            crop = img.crop(box)
            if crop.size[0] == 0 or crop.size[1] == 0:
                continue
            t = self.preprocess(crop).unsqueeze(0).to(self.device)
            with self.torch.no_grad():
                f = self.model.encode_image(t)
                f /= f.norm(dim=-1, keepdim=True)
            feats.append(f.cpu().numpy()[0])
        return np.stack(feats) if feats else np.zeros((0, self.dim))


# ═══════════════════════════════════════════════════════════════════════
# Fallback Encoder: Color Histogram (Offline / No GPU)
# ═══════════════════════════════════════════════════════════════════════

# Vocabulary for the deterministic encoder's text understanding.
# Maps color names and environment/style keywords to histogram bins,
# so text and images project into the same (crude) shared space.

_COLOR_HUES = {  # approximate hue center, 0-1 scale
    "yellow": 0.14, "red": 0.0, "blue": 0.62, "white": None, "black": None,
    "beige": 0.09, "green": 0.33, "gray": None, "orange": 0.08, "pink": 0.92,
}
_ENV_KEYWORDS = {
    "office": ["office", "desk", "workplace", "corporate"],
    "urban_street": ["street", "city", "urban", "sidewalk", "downtown"],
    "park": ["park", "bench", "outdoor", "garden", "trees"],
    "home": ["home", "indoors", "living room", "house", "sofa"],
}
_STYLE_KEYWORDS = {
    "formal": ["formal", "suit", "tie", "professional"],
    "business": ["business", "office", "professional", "blazer"],
    "casual": ["casual", "weekend", "hoodie", "t-shirt", "relaxed"],
    "weekend": ["weekend", "casual", "city walk", "relaxed"],
}


class LocalDeterministicEncoder(BaseEncoder):
    """
    Network-free fallback encoder.

    Produces 64-dim vectors from color histograms (HSV space).
    Only understands COLOR — not garment type, style, or semantics.
    Use CLIPEncoder for production quality.
    """

    def __init__(self):
        self.dim = _LOCAL_DIM

    def _color_bins(self, img: Image.Image, box=None) -> np.ndarray:
        """Extract a 15-bin color histogram from an image region.
        12 hue bins + 3 neutral bins (white/black/gray)."""
        if box:
            img = img.crop(box)
        img = img.resize((32, 32))
        pix = np.array(img).reshape(-1, 3) / 255.0
        hsv = np.array([colorsys.rgb_to_hsv(*p) for p in pix])

        hue_bins = np.zeros(12)
        sat, val = hsv[:, 1], hsv[:, 2]
        colored_mask = sat > 0.15
        for h in hsv[colored_mask, 0]:
            hue_bins[int(h * 12) % 12] += 1

        neutral_bins = np.array([
            np.sum((~colored_mask) & (val > 0.85)),    # white
            np.sum((~colored_mask) & (val < 0.25)),    # black
            np.sum((~colored_mask) & (val >= 0.25) & (val <= 0.85)),  # gray
        ])
        bins = np.concatenate([hue_bins, neutral_bins])
        return bins / (bins.sum() + 1e-6)

    def encode_image(self, path: str) -> np.ndarray:
        """Encode image using spatial color histograms."""
        img = Image.open(path).convert("RGB")
        w, h = img.size
        garment_box = (int(w * 0.28), int(h * 0.20), int(w * 0.72), int(h * 0.55))
        garment_bins = self._color_bins(img, garment_box)
        scene_bins = self._color_bins(img, (0, 0, w, int(h * 0.3)))
        floor_bins = self._color_bins(img, (0, int(h * 0.85), w, h))

        vec = np.concatenate([garment_bins * 2.0, scene_bins, floor_bins,
                              np.zeros(max(0, _LOCAL_DIM - 45))])
        vec = vec[:_LOCAL_DIM] if len(vec) >= _LOCAL_DIM else np.pad(vec, (0, _LOCAL_DIM - len(vec)))
        norm = np.linalg.norm(vec)
        return vec / norm if norm > 0 else vec

    def encode_image_regions(self, path: str, boxes) -> np.ndarray:
        """Encode image regions using color histograms."""
        img = Image.open(path).convert("RGB")
        feats = []
        for box in boxes:
            bins = self._color_bins(img, box)
            vec = np.pad(bins, (0, _LOCAL_DIM - len(bins)))
            n = np.linalg.norm(vec)
            feats.append(vec / n if n > 0 else vec)
        return np.stack(feats) if feats else np.zeros((0, _LOCAL_DIM))

    def encode_text(self, text: str) -> np.ndarray:
        """Encode text by matching keywords to color/env/style bins."""
        text_l = text.lower()

        # Build garment color bins from keyword matches
        garment_bins = np.zeros(12)
        neutral_bins = np.zeros(3)
        for cname, hue in _COLOR_HUES.items():
            if cname in text_l:
                if hue is None:
                    if cname == "white":
                        neutral_bins[0] += 1
                    elif cname == "black":
                        neutral_bins[1] += 1
                    else:
                        neutral_bins[2] += 1
                else:
                    garment_bins[int(hue * 12) % 12] += 1

        g = np.concatenate([garment_bins, neutral_bins])
        g = g / g.sum() if g.sum() > 0 else np.ones(15) / 15

        # Scene/environment bins
        scene_bins = np.ones(15) * 0.02
        for env, kws in _ENV_KEYWORDS.items():
            if any(k in text_l for k in kws):
                scene_bins += 0.3

        floor_bins = np.ones(15) * 0.02

        vec = np.concatenate([g * 2.0, scene_bins, floor_bins])
        vec = vec[:_LOCAL_DIM] if len(vec) >= _LOCAL_DIM else np.pad(vec, (0, _LOCAL_DIM - len(vec)))
        norm = np.linalg.norm(vec)
        return vec / norm if norm > 0 else vec


# ═══════════════════════════════════════════════════════════════════════
# Encoder Factory
# ═══════════════════════════════════════════════════════════════════════

def get_encoder(prefer_clip=True):
    """
    Return the best available encoder.

    If prefer_clip=True (default), tries to load CLIPEncoder first.
    Falls back to LocalDeterministicEncoder if CLIP dependencies are missing.
    """
    if prefer_clip:
        try:
            return CLIPEncoder()
        except Exception as e:
            print(f"[encoders] CLIP unavailable: {e}")
            print("[encoders] Falling back to LocalDeterministicEncoder (color-only)")
    return LocalDeterministicEncoder()
