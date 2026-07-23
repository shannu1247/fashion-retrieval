# Fashion & Context Retrieval Engine — Concept & Approach Explanation

## 1. Project Vision & Core Challenge

The goal of this project is to build an intelligent, context-aware fashion retrieval system capable of interpreting natural language search queries across three key dimensions:
1. **Garment & Attribute Specifics**: e.g., *"bright yellow raincoat"*, *"blue button-down shirt"*.
2. **Context & Environment**: e.g., *"inside a modern office"*, *"park bench setting"*.
3. **Style & Vibe**: e.g., *"casual weekend outfit"*, *"formal business attire"*.

---

## 2. Why "Vanilla CLIP" Fails on Fashion Queries

A naive implementation of CLIP takes an image, passes it through a vision encoder to get **one global vector**, and compares it with the query vector. 

This approach breaks down on fashion retrieval due to **Compositionality & Attribute Blending**:

```
Query: "A red tie and a white shirt"

Vanilla CLIP:
Image Vector (Global average of red + white + person + background)
     vs.
Query Vector ("red tie white shirt")

Result: Blends red and white across the entire frame.
Cannot distinguish between (Red Tie + White Shirt) vs (White Tie + Red Shirt).
```

---

## 3. Our Multi-Region Compositional Architecture

To solve this compositionality bottleneck, we engineered a **4-stage fashion retrieval pipeline** that goes beyond standard global embedding search:

```
[Raw Image] ───> [Face & Region Detection] ───> [Multi-Region Embeddings]
                                                        │
[Text Query] ──> [Query Slot Parser] ──────> [3-Signal Fusion Retriever] ──> [Ranked Results]
```

### Stage 1: Face-Anchored Region Proposals (`indexer/attribute_extractor.py`)
- Standard center-crops fail on fashion photos due to varying camera framing (close-ups, full-body runway shots, sitting poses).
- We utilize OpenCV face detection as a dynamic anatomical anchor. Torso (`upper_garment`), legs (`lower_garment`), and frame bounds are computed relative to the detected face.

### Stage 2: Dual Vector Indexing (`indexer/build_index.py`)
- We extract **Global Embeddings** (full image vibe/scene) AND **Region Embeddings** (cropped upper/lower garment patches).
- Both are indexed into FAISS (`global.index` and `regions.index`), maintaining an explicit mapping (`region_owner.npy`) connecting regions back to parent images.

### Stage 3: Proximity-Based Query Slot Parsing (`retriever/query_parser.py`)
- We parse free-text queries into structured attribute slots by binding colors to their nearest preceding garment noun:
  - `"A red tie and a white shirt"` $\rightarrow$ `[Slot(color='red', garment='tie'), Slot(color='white', garment='shirt')]`
  - Also extracts explicit environment targets (`office`, `park`, `street`) and style targets (`formal`, `casual`).

### Stage 4: 3-Signal Fusion Scoring (`retriever/search.py`)
Each candidate image is evaluated using a weighted tri-part scoring function:

$$\text{Score} = w_{\text{global}} \cdot \text{Sim}_{\text{global}} + w_{\text{region}} \cdot \sum_{\text{slots}} \text{Sim}_{\text{best\_region}} + w_{\text{attr}} \cdot \text{Bonus}_{\text{metadata}}$$

- **Global Signal ($w=0.5$)**: Captures overall background vibe and environment context.
- **Region Slot Signal ($w=0.4$)**: Compares each parsed `(color, garment)` slot directly against the candidate's cropped garment region vectors, resolving color-swapping errors.
- **Attribute Bonus Signal ($w=0.1$)**: Grants structured bonuses for explicit zero-shot tag matches (environment, style, dominant HSV colors).

---

## 4. Scalability Strategy (1M+ Images)

If the dataset grows to 1 million+ images, the system is designed to scale via:
1. **FAISS Vector Quantization**: Transition from `IndexFlatIP` (exact search) to `IndexIVFPQ` (Inverted File Index with Product Quantization) for millisecond approximate vector search.
2. **Metadata Pre-Filtering**: Use SQL/NoSQL indexing on zero-shot metadata (`environment`, `style`) to filter candidates before executing region-level vector re-ranking.
3. **Category Sharding**: Partition the region index by garment category (`upper_garment` vs `lower_garment`) so query slots only query relevant sub-indexes.
