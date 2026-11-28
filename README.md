# HospiFind 🩺

A natural-language hospital search over **real hospital locations in India**, powered by a
from-scratch **Ball Tree** spatial index (range search, nearest-neighbour, and k-NN) with
brute-force validation, an interactive folium map, and a leaf-size tuning benchmark.

## Data

- **Source:** [OpenStreetMap](https://www.openstreetmap.org/copyright), fetched live via the
  Overpass API by `ingest_real_data.py`.
- **Dataset:** `india_hospitals_real.csv` (~52,000 hospitals with name + coordinates).
- **Quality filtering:** raw OSM data is cleaned on ingest — mis-tagged non-hospitals
  (e.g. businesses carrying `amenity=hospital`), placeholder names (`".."`, `"1"`),
  unfinished facilities, and duplicate mappings of the same place (same name within
  500 m) are dropped or merged, so results only list healthcare facilities that exist.
- **License:** Data © OpenStreetMap contributors, licensed
  [ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/). Attribution is shown in the app.
- **Honest limitations:** OSM coverage of Indian hospitals varies by region. Only ~2.6% of
  records carry an `emergency` tag and ~0.2% carry a `beds` tag, so those fields mean
  "tagged in OSM", not "verified absent". The "Emergency dept only" filter therefore
  matches only tagged facilities.
- **Synthetic fallback:** `india_hospitals_1m.csv` (the original 1,000,000-row project-
  requirement dataset) is used automatically if the real CSV is absent, so the app always
  runs.

## Quick start

```bash
pip install -r requirements.txt

# 1. (First time, or to refresh data) fetch real hospitals from OpenStreetMap
python ingest_real_data.py

# 2. Run the app
streamlit run app.py

# 3. (Optional) tune the Ball Tree leaf size and regenerate the plot/CSV
python leaf_size_benchmark.py
```

Try queries like `"3 nearest cardiac hospitals near Mumbai"` or
`"emergency hospitals within 8 km of Delhi"`.

## Files

| File | Purpose |
|---|---|
| `app.py` | Streamlit UI: NL query parser, Ball Tree search, map, performance panels |
| `ingest_real_data.py` | Downloads real hospital data (Overpass API) → `india_hospitals_real.csv` |
| `leaf_size_benchmark.py` | Benchmarks leaf sizes → `leaf_size_benchmark_results.csv` + `.png` |
| `requirements.txt` | Python dependencies |

## Regenerating data

`python ingest_real_data.py` retries across multiple Overpass mirrors (including partial-
download failures), filters junk and mis-tagged names, merges duplicate mappings of the
same place, de-duplicates by OSM element ID, maps OSM speciality tags to the app's 16
categories, and validates coordinates inside India's bounding box.
