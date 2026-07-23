# Technical Implementation & Workflow Guide

## 1. Project Directory Layout

```
fashion_retrieval_repo/
├── config.py                  # Environment & path resolution module
├── requirements.txt           # Dependency specifications
├── .env                       # Environment configuration (IMAGES_DIR)
├── run_query.py               # Single query execution CLI
├── evaluate.py                # Evaluation harness (runs all 5 prompt benchmarks)
├── explanation.md             # Theoretical architecture & concept documentation
├── implementation.md          # Implementation & workflow technical guide
│
├── indexer/                   # Part A: Indexing Pipeline
│   ├── __init__.py
│   ├── encoders.py            # CLIP & Local Fallback Encoder interfaces
│   ├── attribute_extractor.py # Face detection, region proposal & HSV colors
│   ├── zero_shot_tagger.py    # Pre-indexing zero-shot classifier
│   └── build_index.py         # Main indexing execution pipeline
│
├── retriever/                 # Part B: Retrieval Pipeline
│   ├── __init__.py
│   ├── query_parser.py        # Proximity-based query slot parser
│   └── search.py              # 3-signal fusion retriever engine
│
└── assets/                    # Index persistence artifacts (Auto-generated)
    ├── global.index           # FAISS index for full images (512D)
    ├── regions.index          # FAISS index for garment crops (512D)
    ├── region_owner.npy       # Region-to-image mapping array
    ├── region_names.json      # Region name metadata list
    └── index_meta.jsonl       # Jsonlines metadata & zero-shot confidence tags
```

---

## 2. Core Technical Components

### A. Encoder Layer (`indexer/encoders.py`)
- **`CLIPEncoder`**: Loads `open_clip` with `ViT-B-32` (`laion2b_s34b_b79k`). Encodes image inputs and text queries into L2-normalized 512-dimensional vectors.
- **`LocalDeterministicEncoder`**: An offline fallback using 15-bin HSV color histograms across 3 spatial strips (garment, top background, bottom ground) producing 64D normalized vectors.

### B. Indexer Pipeline (`indexer/build_index.py`)
1. Scans images from configured directory (`val_test2020/test`).
2. Generates a global 512D CLIP embedding per image.
3. Performs face detection (`cv2.CascadeClassifier`) and extracts `upper_garment` and `lower_garment` bounding boxes.
4. Generates 512D CLIP region embeddings for each crop.
5. Runs zero-shot prompts for environment (`office`, `urban_street`, `park`, `home`), style (`formal`, `business`, `casual`, `weekend`), and garment types (`blazer`, `raincoat`, `t_shirt`, etc.).
6. Saves FAISS indexes (`global.index`, `regions.index`) and metadata (`index_meta.jsonl`) to `assets/`.

### C. Query Parser (`retriever/query_parser.py`)
- Extracts color terms, garment nouns, environment keywords, and style keywords.
- Binds each garment noun to its closest preceding color term in character offset space.
- Produces a `ParsedQuery` containing `slots`, `environment`, and `style`.

### D. Search Engine (`retriever/search.py`)
- Executes vector search across `global.index` and `regions.index`.
- Aggregates scores using the multi-signal weighting formula.
- Ranks candidate images and returns top-$k$ matches alongside detailed confidence tags.

---

## 3. How to Run & Verify

### Step 1: Environment Setup
Ensure virtual environment is activated and dependencies are installed:
```bash
pip install -r requirements.txt
```

### Step 2: Build Index
Index the dataset (Run on custom batch or full dataset):
```bash
# Index first 100 images for quick setup
python indexer/build_index.py --limit 100

# Build full index for all 3,200 images
python indexer/build_index.py
```

### Step 3: Run Evaluation Queries
Execute the 5 evaluation prompts from the assignment:
```bash
python evaluate.py
```

### Step 4: Run Ad-hoc Search Queries
Run any custom query and copy matching images to `results/`:
```bash
python run_query.py "A red tie and a white shirt in a formal setting." --k 5
```
