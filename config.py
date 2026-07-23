"""
config.py
---------
Central configuration for the Fashion Retrieval System.

Resolves the path to the image dataset using this priority:
  1. IMAGES_DIR in .env file (project root)
  2. --images-dir CLI flag
  3. GLANCE_IMAGES_DIR environment variable
  4. Auto-scan for common locations (test/, data/images/)
"""

import os
import sys

# ── Project paths ──────────────────────────────────────────────────────
REPO_ROOT   = os.path.dirname(os.path.abspath(__file__))
ASSETS_DIR  = os.path.join(REPO_ROOT, "assets")
RESULTS_DIR = os.path.join(REPO_ROOT, "results")

# Supported image file extensions
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


# ── .env loader (lightweight, no extra dependency) ─────────────────────
def _load_dotenv():
    """Read key=value pairs from .env file in project root."""
    env_file = os.path.join(REPO_ROOT, ".env")
    if not os.path.isfile(env_file):
        return {}
    pairs = {}
    with open(env_file, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if "=" in line:
                key, val = line.split("=", 1)
                pairs[key.strip()] = val.strip()
    return pairs

_dotenv = _load_dotenv()


def _dir_has_files(d):
    """Return True if directory exists and contains at least one file."""
    try:
        return any(True for _ in os.scandir(d))
    except Exception:
        return False


def resolve_images_dir():
    """
    Resolve the images directory using priority:
      1. .env file  →  IMAGES_DIR=...
      2. CLI flag   →  --images-dir "..."
      3. Env var    →  GLANCE_IMAGES_DIR
      4. Auto-scan  →  test/, ../test, data/images/
    """
    # 1. .env file
    env_path = _dotenv.get("IMAGES_DIR")
    if env_path and os.path.isdir(env_path):
        return os.path.abspath(env_path)

    # 2. CLI flag
    if "--images-dir" in sys.argv:
        idx = sys.argv.index("--images-dir")
        if idx + 1 < len(sys.argv):
            return sys.argv[idx + 1]

    # 3. Environment variable
    env_var = os.environ.get("GLANCE_IMAGES_DIR")
    if env_var and os.path.isdir(env_var):
        return os.path.abspath(env_var)

    # 4. Auto-scan common locations
    candidates = [
        os.path.join(REPO_ROOT, "test"),
        os.path.join(REPO_ROOT, "..", "test"),
        os.path.join(REPO_ROOT, "..", "..", "test"),
        os.path.join(REPO_ROOT, "data", "images"),
    ]
    for c in candidates:
        if os.path.isdir(c) and _dir_has_files(c):
            return os.path.abspath(c)

    raise FileNotFoundError(
        "Could not locate the images folder.\n"
        "Options:\n"
        "  1. Set IMAGES_DIR in the .env file\n"
        '  2. Pass --images-dir "C:\\path\\to\\test"\n'
        "  3. Set GLANCE_IMAGES_DIR environment variable\n"
    )


# ── Cached accessor ───────────────────────────────────────────────────
_cached_images_dir = None

def get_images_dir():
    """Get the images directory (resolved once, then cached)."""
    global _cached_images_dir
    if _cached_images_dir is None:
        _cached_images_dir = resolve_images_dir()
    return _cached_images_dir


def list_images(images_dir):
    """Recursively list all image files in a directory, sorted."""
    paths = []
    for root, _, files in os.walk(images_dir):
        for fn in files:
            if os.path.splitext(fn)[1].lower() in IMG_EXTS:
                paths.append(os.path.join(root, fn))
    paths.sort()
    return paths
