# PROJECT_DETAILS.md — HospiFind 🩺

## Complete Technical Documentation & Architecture Report

---

### 1. Executive Summary

**HospiFind** is a high-performance geospatial intelligence and decision-support application developed to index, search, and navigate healthcare facilities across India. Built under the **CAIR-DRDO (Centre for Artificial Intelligence and Robotics)** project scope, the system addresses the challenge of sub-millisecond spatial search across nationwide coordinate databases without relying on external GIS databases (such as PostGIS, MongoDB Geospatial, or Elasticsearch).

The core engine is powered by a **from-scratch 2D Metric Ball Tree** optimized for spherical planetary geometry using the **Haversine great-circle distance metric**. It features:
- In-traversal predicate pushdown (emergency care, bed count, and specialty filters evaluated during search).
- Multi-tier location resolution covering all 28 Indian States, 8 Union Territories, suburban localities, fuzzy typo correction, and live geocoding.
- Formal ground-truth verification comparing Ball Tree queries against an exhaustive brute-force baseline.
- An interactive Streamlit web application with customized dark terminal aesthetics and clustered Folium Leaflet mapping.

---

### 2. Problem Statement & Design Objectives

1. **Curvature of Spherical Coordinates**:
   Standard spatial data structures like $k$-d trees partition space using axis-aligned orthogonal hyperplanes. In geographic coordinate space $(\text{latitude}, \text{longitude})$, degree distances distort significantly as latitude diverges from the equator, causing planar approximations to fail.
2. **Search Performance at Scale**:
   Linear brute-force scans ($\mathcal{O}(N)$) become sluggish and compute-heavy on large nationwide point collections. A hierarchical spatial partitioning tree provides logarithmic average query complexity ($\mathcal{O}(\log N)$).
3. **Filter-Aware $k$-NN Retrieval**:
   A naive $k$-NN search followed by post-filtering often returns fewer than $k$ results or empty sets when strict criteria are applied (e.g. "3 nearest cardiac hospitals"). The engine must filter candidates *during* spatial branch traversal.
4. **Resilient Local Navigation**:
   Users search by diverse terms: metropolitan names, districts, local towns, suburban junctions, and informal spellings with typos. The system must resolve any location across India.

---

### 3. Core Architecture & Component Diagram

```
+-------------------------------------------------------------------------+
|                              USER INTERFACE                             |
|  - Streamlit Web Dashboard (Space Grotesk & IBM Plex Typography)        |
|  - Natural Language Prompt Parser (Regex & Intent Extraction)           |
|  - Sidebar: Search Any Place / State & District / GPS Geolocation      |
|  - Origin Telemetry HUD Card (Coordinates, Status Pill, Accuracy)       |
+------------------------------------+------------------------------------+
                                     |
                                     v
+------------------------------------+------------------------------------+
|                      LOCATION RESOLUTION ENGINE                         |
|  1. Preloaded District Database: 28 States + 8 UTs (districts.py)       |
|  2. Locality Index: Notable suburbs & towns (e.g. Pantheerankavu)       |
|  3. Fuzzy Typo Matcher: difflib close-match algorithm (cutoff: 0.72)    |
|  4. Live Fallback: OpenStreetMap Nominatim Geocoding API                |
+------------------------------------+------------------------------------+
                                     |
                       (Latitude, Longitude Origin)
                                     v
+------------------------------------+------------------------------------+
|                        BALL TREE SPATIAL INDEX                          |
|  - Haversine Spherical Distance Metric (Earth Radius = 6,371 km)        |
|  - Recursive Pivot & Radius Bounding Spheres Construction               |
|  - Range Search: Spherical boundary pruning condition                   |
|  - Nearest Neighbor (NN) & k-NN: Branch-and-bound via Max-Heap          |
|  - In-Traversal Predicate Pushdown: keep(hospital)                      |
+------------------+---------------------------------+--------------------+
                   |                                 |
                   v                                 v
+------------------+---------------+ +---------------+--------------------+
|        BRUTE FORCE VALIDATOR     | |          MAP & UI RENDERER         |
|  - Exhaustive scan (O(N))        | |  - Folium Leaflet Map with Clusters|
|  - Microsecond latency benchmark | |  - Distance badges & bed counts    |
|  - % Match overlap check (100%)  | |  - Microsecond speedup metrics     |
+----------------------------------+ +------------------------------------+
```

---

### 4. Mathematical Formulation & Spatial Indexing

#### 4.1 The Haversine Great-Circle Distance Metric
For any two coordinates on Earth $(\phi_1, \lambda_1)$ and $(\phi_2, \lambda_2)$ in radians:

$$\Delta\phi = \phi_2 - \phi_1, \quad \Delta\lambda = \lambda_2 - \lambda_1$$

$$a = \sin^2\left(\frac{\Delta\phi}{2}\right) + \cos(\phi_1) \cdot \cos(\phi_2) \cdot \sin^2\left(\frac{\Delta\lambda}{2}\right)$$

$$d = 2 \cdot R \cdot \arcsin\left(\sqrt{a}\right)$$

where $R = 6,371\text{ km}$ is the volumetric mean radius of the Earth.

#### 4.2 Ball Tree Node Definition
Each node $N$ in the tree encompasses a subset of spatial coordinates:
- **Pivot $(\text{lat}_p, \text{lon}_p)$**: Centroid or maximum divergence point chosen to partition the points.
- **Radius $r_N$**: Maximum great-circle distance from the pivot to any descendant point:
  $$r_N = \max_{p \in \text{descendants}(N)} \text{Haversine}(\text{pivot}_N, p)$$
- **Left Child**: Subtree containing points closer to the partition median.
- **Right Child**: Subtree containing points farther from the partition median.
- **Leaf Points**: Bucket of raw coordinate records stored when $|P| \le \text{leaf\_size}$.

#### 4.3 Pruning Rules
1. **Range Search Pruning**:
   For a query point $Q$ with search radius $r$:
   $$\text{If } \text{Haversine}(Q, \text{pivot}_N) - r_N > r \implies \text{Prune entire subtree } N$$
2. **$k$-Nearest Neighbor Pruning**:
   Maintains a max-heap of the $k$ best points found so far. Let $d_{\text{worst}}$ be the distance to the farthest point currently in the heap:
   $$\text{If } |heap| = k \text{ and } \text{Haversine}(Q, \text{pivot}_N) - r_N \ge d_{\text{worst}} \implies \text{Prune subtree } N$$

#### 4.4 In-Traversal Predicate Pushdown
In standard pipelines, spatial retrieval and tabular filtering are decoupled:
$$\text{Query} \xrightarrow{k\text{-NN}} \text{Top } k \xrightarrow{\text{Filter}} \text{Results (may be } < k \text{ or empty)}$$

HospiFind evaluates the predicate $\text{keep}(h)$ *inside* the tree recursion:
$$\text{Query} \xrightarrow{\text{Tree Traversal with } \text{keep}(h)} \text{Guaranteed Top } k \text{ Matching Facilities}$$

---

### 5. Data Pipeline & Cleaning Engine (`ingest_real_data.py`)

The dataset is ingested directly from OpenStreetMap (OSM) via the Overpass API:
1. **Redundant Mirror Ingestion**: Queries Overpass servers (`overpass-api.de`, `kumi.systems`, `private.coffee`) with fallback retry on rate-limiting.
2. **Quality & Junk Filtering**:
   - Drops non-medical commercial entities carrying incorrect `amenity=hospital` tags (e.g., cyber cafes, IT software shops, repair centers, grocery stores).
   - Drops unfinished, proposed, or demolished projects.
   - Requires positive healthcare keywords (`hospital`, `clinic`, `nursing`, `dispensary`, `phc`, `chc`, etc.).
3. **Spatial Deduplication**:
   - Entities with matching normalized names within a **500-meter radius** are merged into a single entry, preserving the highest recorded bed count and verified tags.
4. **Specialty Mapping**:
   - Maps heterogeneous OSM tags into 16 clean clinical categories: *General, Multi-speciality, Cardiac, Neurology, Orthopaedic, Paediatric, Oncology, Maternity, Eye & ENT, Trauma & Emergency, Dermatology, Urology, Nephrology, Pulmonology, Gastroenterology*.
5. **Medical Title Casing with Acronym Protection**:
   - Converts raw uppercase or lowercase text into clean Title Case while preserving standard healthcare abbreviations: `AIIMS`, `PHC`, `CHC`, `UHC`, `ESI`, `ENT`, `ICU`, `DH`, `RH`, `MCH`, `GH`, `INHS`.
6. **Resulting Dataset**:
   - Produced [`india_hospitals_real.csv`](file:///c:/Users/Athul%20Manoj/OneDrive/Desktop/CAIR-DRDO/Proj1/india_hospitals_real.csv) containing **52,100 clean, verified healthcare facilities**.

---

### 6. Location Resolution System (`districts.py` + `app.py`)

HospiFind resolves geographic queries through a multi-stage pipeline:

```
User Query Input (e.g. "hospitals near pantheerankvu")
                       │
                       ▼
   Stage 1: Offline District / City Database Lookup
   [Matches 750+ pre-indexed districts & major cities across all states]
                       │ (Miss)
                       ▼
   Stage 2: Offline Suburb & Town Localities Lookup
   [Matches notable localities: Pantheerankavu, Kakkanad, Whitefield, etc.]
                       │ (Miss)
                       ▼
   Stage 3: Fuzzy Typo Matching Engine (difflib)
   [Similarity ratio cutoff: 0.72 — matches "pantheerankvu" -> Pantheerankavu]
                       │ (Miss)
                       ▼
   Stage 4: Live OSM Nominatim Geocoding API
   [Queries openstreetmap.org for arbitrary unindexed villages/landmarks]
                       │
                       ▼
          (Latitude, Longitude) Emitted to Map & Ball Tree
```

---

### 7. Empirical Benchmarks & Leaf Size Tuning (`leaf_size_benchmark.py`)

A spatial Ball Tree's operational efficiency depends on its `leaf_size`. 
- **Small `leaf_size`**: Deeper tree, higher memory overhead, more pivot calculations, but tighter spatial pruning.
- **Large `leaf_size`**: Shallow tree, faster construction, but higher linear scanning cost at each leaf.

The benchmark suite evaluated leaf sizes from $5$ to $200$ across 52,100 records:

| Leaf Size | Build Time (s) | Avg Range Search (ms) | Avg k-NN Search (ms) | Total Nodes | Leaf Count | Tree Height | Theoretical Height |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 5 | 1.86 s | 0.78 ms | 0.67 ms | 32,767 | 16,384 | 14 | 14 |
| 10 | 1.91 s | 0.85 ms | 0.70 ms | 16,383 | 8,192 | 13 | 13 |
| 15 | 1.94 s | 0.75 ms | 0.62 ms | 8,191 | 4,096 | 12 | 12 |
| **20 (Default)** | **1.92 s** | **0.65 ms** | **0.79 ms** | **8,191** | **4,096** | **12** | **12** |
| 30 | 2.07 s | 0.77 ms | 0.89 ms | 4,095 | 2,048 | 11 | 11 |
| 50 | 1.86 s | 1.24 ms | 0.83 ms | 3,847 | 1,924 | 11 | 11 |
| 100 | 1.58 s | 1.20 ms | 1.08 ms | 2,047 | 1,024 | 10 | 10 |
| 200 | 1.43 s | 0.91 ms | 1.45 ms | 1,023 | 512 | 9 | 9 |

**Key Finding**: A `leaf_size` of **20** achieves the lowest range search latency (**0.65 ms**) while maintaining a compact tree height of 12 (matching theoretical lower bound).

---

### 8. Project File Manifest

```
CAIR-DRDO/Proj1/
│
├── app.py                         # Main Streamlit web application & Ball Tree engine
├── districts.py                   # 28 States, 8 UTs, & local suburb coordinates database
├── india_hospitals_real.csv       # Clean dataset of 52,100 real Indian hospitals
├── ingest_real_data.py            # Live OpenStreetMap Overpass API ingestion pipeline
├── leaf_size_benchmark.py         # Leaf-size empirical performance tuning script
├── leaf_size_benchmark_plot.png   # Multi-panel visualization chart of tuning metrics
├── leaf_size_benchmark_results.csv# Tabular output from leaf size benchmarks
├── requirements.txt               # Project Python runtime dependencies
├── .gitignore                     # Git ignore rules for logs, bytecode, and virtual environments
├── README.md                      # Overview and quickstart documentation
└── PROJECT_DETAILS.md             # Complete technical architecture report (this document)
```

---

### 9. Installation & Execution Guide

#### Prerequisites
- Python 3.10+ (tested on Python 3.14)
- Pip package manager

#### Setup Steps

```bash
# 1. Clone repository
git clone https://github.com/AthulManoj760/HospiFind.git
cd HospiFind

# 2. Install dependencies
pip install -r requirements.txt

# 3. Launch the web application
python -m streamlit run app.py
```

The application will start the local web server and open:
👉 **`http://localhost:8501`**

#### Execution Modes
- **Run Benchmark Suite**:
  ```bash
  python leaf_size_benchmark.py
  ```
- **Refresh Hospital Data from OSM**:
  ```bash
  python ingest_real_data.py
  ```

---

### 10. Licensing & Attribution

- **Hospital Data**: © [OpenStreetMap](https://www.openstreetmap.org/copyright) contributors, licensed under the **Open Database License (ODbL) 1.0**.
- **Basemap Tiles**: Rendered via OpenStreetMap Leaflet standard tiles (no proprietary API keys required).
- **Project Framework**: Developed for CAIR-DRDO spatial search and autonomous spatial intelligence research.
