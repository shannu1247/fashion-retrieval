# Multimodal Fashion & Context Retrieval

An intelligent image search engine that retrieves fashion images from a database based on natural language descriptions. Built for the **Glance ML Internship Assignment**.

The system understands not just *what* someone is wearing, but *where* they are and the *vibe* of their attire — handling multi-attribute, compositional queries like *"A red tie and a white shirt in a formal setting"*.

## Architecture Overview

The system has two main pipelines:

### Part A: The Indexer (`indexer/`)
Processes raw images into a searchable format:

1. **Global Embedding** — Encodes each whole image with CLIP (ViT-B-32) for overall scene/style matching
2. **Region Embeddings** — Detects the person via face detection, proposes upper/lower garment bounding boxes, encodes each region separately
3. **Zero-Shot Tagging** — Classifies environment (office/street/park/home), style (formal/casual/business/weekend), and garment type using CLIP zero-shot classification
4. **Color Extraction** — Extracts dominant color per region using HSV analysis

### Part B: The Retriever (`retriever/`)
Searches the index using a 3-signal scoring formula:

```
score = 0.5 × global_similarity    (scene/vibe match)
      + 0.4 × region_slot_match    (compositional attributes)
      + 0.1 × metadata_bonus       (zero-shot tag precision)
```

**Region-level matching** is what solves the compositionality problem: the query parser breaks *"red tie and white shirt"* into two slots — `(red, tie)` and `(white, shirt)` — and matches each independently against garment-region embeddings.

## Project Structure

```
fashion_retrieval_repo/
├── config.py                  # Path resolution & global settings
├── requirements.txt           # Python dependencies
├── .env                       # Dataset path (IMAGES_DIR=...)
├── run_query.py               # CLI: single query → top-k results
├── evaluate.py                # Runs all 5 evaluation queries
│
├── indexer/                   # Part A: Indexing pipeline
│   ├── encoders.py            #   CLIP + fallback encoder
│   ├── attribute_extractor.py #   Face detection + region proposal + colors
│   ├── zero_shot_tagger.py    #   Zero-shot environment/style/garment tags
│   └── build_index.py         #   Main indexing script
│
├── retriever/                 # Part B: Retrieval pipeline
│   ├── query_parser.py        #   NL query → structured slots
│   └── search.py              #   3-signal ranked retrieval
│
├── data/                      # Optional synthetic data generator
│   └── generate_dataset.py
│
└── assets/                    # Auto-generated index files
    ├── global.index           #   FAISS index (1 vector/image)
    ├── regions.index          #   FAISS index (3 regions/image)
    ├── region_owner.npy       #   Region → image mapping
    ├── region_names.json      #   Region → name mapping
    └── index_meta.jsonl       #   Per-image metadata & tags
```

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure dataset path

Edit `.env` to point to your images directory:

```
IMAGES_DIR=C:\path\to\val_test2020\test
```
## Dataset

The dataset is not included in this repository due to its size.

You can download it from Google Drive:

📂 **Dataset:**  
https://drive.google.com/drive/folders/1mrVACQqvnlbTTBGZws0BxyOz3BsvW5QR?usp=sharing


### 3. Build the index

```bash
# Quick test (50 images, ~2 min)
python indexer/build_index.py --limit 50

# Full index (all images)
python indexer/build_index.py
```

### 4. Run queries

```bash
# Single query
python run_query.py "A person in a bright yellow raincoat."

# With more results
python run_query.py "A red tie and a white shirt" --k 10

# All 5 evaluation queries
python evaluate.py
```

## Evaluation Queries

| # | Category | Query |
|---|----------|-------|
| 1 | Attribute Specific | "A person in a bright yellow raincoat." |
| 2 | Contextual/Place | "Professional business attire inside a modern office." |
| 3 | Complex Semantic | "Someone wearing a blue shirt sitting on a park bench." |
| 4 | Style Inference | "Casual weekend outfit for a city walk." |
| 5 | Compositional | "A red tie and a white shirt in a formal setting." |

## Key Design Decisions

| Decision | Why |
|----------|-----|
| **Region-level matching** | Solves compositionality — "red shirt, blue pants" ≠ "blue shirt, red pants" |
| **Zero-shot tagging at index time** | Enables cheap metadata filtering at query time |
| **Face-anchored region proposals** | Works on real-world photos with varied framing |
| **3-signal scoring** | Blends semantic similarity + compositional precision + attribute matching |
| **FAISS IndexFlatIP** | Simple, exact search. Swap for IndexIVFPQ at scale (1M+ images) |

## Scalability

The current brute-force approach works well for datasets up to ~100K images. For 1M+:
- Replace `IndexFlatIP` with `IndexIVFPQ` (approximate nearest neighbor)
- Pre-filter by environment/style metadata before region-level re-ranking
- Shard region indices by garment category
- Batch embedding computation with a worker pool

## Dependencies

- `torch` — PyTorch for neural network inference
- `open_clip_torch` — OpenCLIP for CLIP model
- `faiss-cpu` — Facebook's vector similarity search
- `opencv-python` — Face detection (Haar cascade)
- `pillow` — Image loading/manipulation
- `numpy` — Numerical computing
- `scikit-learn` — Evaluation utilities
