"""
zero_shot_tagger.py
--------------------
Zero-shot classification for fashion images.

HOW IT WORKS:
  At index time, each image is classified for environment, style, and
  garment type WITHOUT any training labels. Instead, we use the standard
  CLIP zero-shot recipe:

  1. Define a vocabulary of candidate text prompts per category
     (e.g., "a photo of a person in an office interior")
  2. Encode each prompt into the same embedding space as the image
  3. Pick the prompt with the highest cosine similarity as the label

WHY AT INDEX TIME:
  Pre-computing these tags lets the retriever cheaply pre-filter images
  (e.g., only search "office" images when the query says "office")
  instead of doing expensive semantic matching against every image.
"""

from __future__ import annotations

# ── Classification vocabularies ──────────────────────────────────────
# Each maps a label name to a descriptive text prompt that CLIP can
# compare against image embeddings.

ENV_VOCAB = {
    "office":       "a photo of a person in an office interior",
    "urban_street": "a photo of a person on an urban city street",
    "park":         "a photo of a person outdoors in a park",
    "home":         "a photo of a person indoors at home",
}

STYLE_VOCAB = {
    "formal":   "a person dressed in formal attire",
    "business": "a person dressed in business professional attire",
    "casual":   "a person dressed in casual attire",
    "weekend":  "a person dressed in relaxed weekend streetwear",
}

GARMENT_VOCAB = {
    "blazer":         "a person wearing a blazer",
    "button_down":    "a person wearing a button-down shirt",
    "hoodie":         "a person wearing a hoodie",
    "t_shirt":        "a person wearing a t-shirt",
    "raincoat":       "a person wearing a raincoat",
    "formal_dress":   "a person wearing a formal dress",
    "tie_and_shirt":  "a person wearing a shirt and tie",
    "jeans_and_tee":  "a person wearing jeans and a t-shirt",
}

# Cache text embeddings so we don't re-encode the same prompts per image
_text_embed_cache = {}


def _cached_text_embed(encoder, phrase):
    """Encode a text phrase, caching the result for reuse."""
    key = (id(encoder), phrase)
    if key not in _text_embed_cache:
        _text_embed_cache[key] = encoder.encode_text(phrase)
    return _text_embed_cache[key]


def classify(encoder, image_vec, vocab: dict):
    """
    Zero-shot classify an image vector against a text vocabulary.

    Returns:
        (best_label, best_score, all_scores)
    """
    best_label, best_score = None, float("-inf")
    scores = {}
    for label, phrase in vocab.items():
        tvec = _cached_text_embed(encoder, phrase)
        s = float(image_vec @ tvec)
        scores[label] = s
        if s > best_score:
            best_score, best_label = s, label
    return best_label, best_score, scores


def classify_environment(encoder, image_vec):
    """Classify the environment/setting of an image."""
    return classify(encoder, image_vec, ENV_VOCAB)


def classify_style(encoder, image_vec):
    """Classify the style/formality of an image."""
    return classify(encoder, image_vec, STYLE_VOCAB)


def classify_garment(encoder, region_vec):
    """Classify the garment type from a region embedding."""
    return classify(encoder, region_vec, GARMENT_VOCAB)
