<p align="center">
  <img src="hospifind_brand.png" alt="HospiFind Logo" width="360" />
</p>

# HospiFind 🩺

A high-performance geospatial hospital search engine over **real healthcare facilities across India**, powered by a from-scratch **2D Metric Ball Tree** (Haversine great-circle distance metric), in-traversal predicate pushdown, interactive clustered maps, multi-tier location resolution, and formal brute-force correctness verification.

> 📄 For exhaustive mathematical formulation, algorithmic complexity, and architecture analysis, see **[PROJECT_DETAILS.md](PROJECT_DETAILS.md)**.

---

## 🌟 Key Features

- **Custom Ball Tree Spatial Index**: Built completely from scratch without external spatial libraries. Implements spherical bounding spheres using the Haversine metric ($R = 6,371\text{ km}$).
- **Sub-Millisecond Queries**: Range search, Nearest Neighbor (NN), and $k$-NN execution in $\approx 0.65\text{ ms} - 0.79\text{ ms}$ ($\approx 15\times - 30\times$ faster than brute force).
- **In-Traversal Predicate Pushdown**: Evaluates filters (emergency care, bed count, and 16 medical specialties) *during* tree traversal to guarantee $k$ matching candidates.
- **Multi-Tier Location Engine**: Resolves all 28 Indian States, 8 Union Territories (~750+ districts), suburban localities (e.g., Pantheerankavu, Kakkanad), fuzzy typo autocorrection (`difflib`), and live OpenStreetMap Nominatim geocoding.
- **Formal Verification**: Every search is cross-validated in real-time against an exhaustive brute-force scan to guarantee 100% ground-truth accuracy.
- **Interactive UI & Mapping**: Built with Streamlit, custom dark terminal styling, and Leaflet OpenStreetMap tiles with marker clustering.
- **Telemetry HUD**: Displays real-time GPS coordinates and lock status badges (`ORIGIN TARGET ● LOCKED`).

---

## 📊 Data Source & Quality

- **Source:** [OpenStreetMap](https://www.openstreetmap.org/copyright), fetched live via the Overpass API by `ingest_real_data.py`.
- **Dataset:** `india_hospitals_real.csv` (**52,100 verified hospitals** across India).
- **Quality Filtering:** Raw OSM records are sanitized on ingest — non-medical commercial entities (mis-tagged shops, cyber cafes), placeholder names, and unfinished facilities are purged.
- **Spatial Deduplication:** Duplicate mappings of the same hospital within **500 meters** are merged into a canonical record, preserving the highest recorded bed count and emergency tags.
- **Casing & Acronyms:** Hospital names are converted to Title Case while preserving standard healthcare abbreviations (`AIIMS`, `PHC`, `CHC`, `ESI`, `ICU`, etc.).
- **License:** Data © OpenStreetMap contributors, licensed [ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/).

---

## 🚀 Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the application
python -m streamlit run app.py

# 3. (Optional) Run the Ball Tree leaf-size benchmark suite
python leaf_size_benchmark.py

# 4. (Optional) Re-fetch / update real hospital data from OpenStreetMap
python ingest_real_data.py
```

Try queries like:
- `"Hospitals near Pantheerankavu"`
- `"3 nearest cardiac hospitals near Mumbai"`
- `"Emergency hospitals within 8 km of Delhi"`
- `"Top 5 pediatric hospitals in Bengaluru"`

---

## 📁 Repository Structure

| File | Purpose |
|---|---|
| `app.py` | Main Streamlit web application: custom Ball Tree engine, prompt parser, Folium map, and HUD |
| `districts.py` | Geospatial database covering 28 states, 8 UTs (~750+ districts), and local suburbs |
| `india_hospitals_real.csv` | Clean dataset containing 52,100 real Indian healthcare facilities |
| `ingest_real_data.py` | Overpass API ingestion pipeline with deduplication, cleaning, and tag normalization |
| `leaf_size_benchmark.py` | Benchmarks leaf sizes ($5 \le \text{leaf\_size} \le 200$) to determine optimal tree configuration |
| `leaf_size_benchmark_results.csv` | Recorded benchmark data (build time, query latency, tree height, node counts) |
| `leaf_size_benchmark_plot.png` | Performance visualization plots generated from benchmark data |
| `PROJECT_DETAILS.md` | Comprehensive technical specification, algorithmic formulation, and design documentation |
| `requirements.txt` | Python runtime dependencies |
| `.gitignore` | Ignores Python bytecode caches, temporary logs, and environment folders |
