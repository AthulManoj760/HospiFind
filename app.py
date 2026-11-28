"""
HospiFind — Ball Tree Range + NN/kNN Search
Real hospitals across India (OpenStreetMap). Run: python -m streamlit run app.py
Requires: india_hospitals_real.csv (generate with: python ingest_real_data.py).

Data: © OpenStreetMap contributors, licensed ODbL 1.0.
"""

import math, csv, os, time, re, heapq
import streamlit as st
import folium
from folium.plugins import MarkerCluster
from streamlit_folium import st_folium
from streamlit_geolocation import streamlit_geolocation
from districts import DISTRICTS_BY_STATE, ALL_DISTRICTS

# ── Distance ──────────────────────────────────────────────────────────────────

def haversine(lat1, lon1, lat2, lon2):
    R = 6371
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = math.radians(lat2 - lat1), math.radians(lon2 - lon1)
    a = math.sin(dp/2)**2 + math.cos(p1)*math.cos(p2)*math.sin(dl/2)**2
    return 2 * R * math.asin(math.sqrt(a))

# ── Ball Tree ─────────────────────────────────────────────────────────────────

class BallTree:
    def __init__(self, points, leaf_size=20):
        self.leaf_size, self.height, self.total_nodes, self.leaf_count = leaf_size, 0, 0, 0
        self.root = self._build(points, 0)

    def _build(self, pts, depth):
        if not pts:
            return None
        self.total_nodes += 1
        self.height = max(self.height, depth)
        clat = sum(p["lat"] for p in pts) / len(pts)        #AVG Latitude
        clon = sum(p["lon"] for p in pts) / len(pts)        #AVG Longitude
        pivot = max(pts, key=lambda p: haversine(clat, clon, p["lat"], p["lon"]))
        radius = max(haversine(pivot["lat"], pivot["lon"], p["lat"], p["lon"]) for p in pts)
        node = {"plat": pivot["lat"], "plon": pivot["lon"], "radius": radius,
                "left": None, "right": None, "pts": None}
        if len(pts) <= self.leaf_size:
            node["pts"] = pts
            self.leaf_count += 1
            return node
        srt = sorted(pts, key=lambda p: haversine(pivot["lat"], pivot["lon"], p["lat"], p["lon"]))
        mid = len(srt) // 2
        node["left"], node["right"] = self._build(srt[:mid], depth+1), self._build(srt[mid:], depth+1)
        return node

    def _child_dist(self, qlat, qlon, child):
        return haversine(qlat, qlon, child["plat"], child["plon"]) if child else float("inf")

    def range_search(self, qlat, qlon, r_km, ok=None):   
        out = []
        def go(n):
            if not n or haversine(qlat, qlon, n["plat"], n["plon"]) - n["radius"] > r_km:
                return
            if n["pts"] is not None:
                out.extend((d, p) for p in n["pts"]
                           if (ok is None or ok(p)) and (d := haversine(qlat, qlon, p["lat"], p["lon"])) <= r_km)
                return
            go(n["left"]); go(n["right"])
        go(self.root)
        return sorted(out, key=lambda x: x[0])

    def nearest(self, qlat, qlon, ok=None):
        best = [None, float("inf")]
        def go(n):
            if not n or haversine(qlat, qlon, n["plat"], n["plon"]) - n["radius"] > best[1]:
                return
            if n["pts"] is not None:
                for p in n["pts"]:
                    if ok is not None and not ok(p):
                        continue
                    d = haversine(qlat, qlon, p["lat"], p["lon"])
                    if d < best[1]:
                        best[0], best[1] = p, d
                return
            dl, dr = self._child_dist(qlat, qlon, n["left"]), self._child_dist(qlat, qlon, n["right"])
            if dl <= dr:
                go(n["left"])
                go(n["right"])
            else:
                go(n["right"])
                go(n["left"])
        go(self.root)
        return best[0], best[1]

    def knn(self, qlat, qlon, k, ok=None):
        heap = []
        tie = 0                      # breaks equal-distance ties so heapq
        def go(n):                   # never compares hospital dicts (TypeError)
            nonlocal tie
            if not n:
                return
            worst = -heap[0][0] if heap else float("inf")
            if haversine(qlat, qlon, n["plat"], n["plon"]) - n["radius"] >= worst and len(heap) >= k:
                return
            if n["pts"] is not None:
                for p in n["pts"]:
                    if ok is not None and not ok(p):
                        continue
                    d = haversine(qlat, qlon, p["lat"], p["lon"])
                    if len(heap) < k:
                        heapq.heappush(heap, (-d, tie, p)); tie += 1
                    elif d < -heap[0][0]:
                        heapq.heapreplace(heap, (-d, tie, p)); tie += 1
                return
            dl, dr = self._child_dist(qlat, qlon, n["left"]), self._child_dist(qlat, qlon, n["right"])
            if dl <= dr:
                go(n["left"])
                go(n["right"])
            else:
                go(n["right"])
                go(n["left"])
        go(self.root)
        return sorted([(-d, p) for d, _, p in heap], key=lambda x: x[0])

    def brute_force_range(self, qlat, qlon, r_km, ok=None):
        pts = self._all_points()
        return sorted(((d, p) for p in pts
                       if (ok is None or ok(p)) and (d := haversine(qlat, qlon, p["lat"], p["lon"])) <= r_km),
                      key=lambda x: x[0])

    def brute_force_knn(self, qlat, qlon, k, ok=None):
        pts = self._all_points()
        cand = ((haversine(qlat, qlon, p["lat"], p["lon"]), p) for p in pts
                if ok is None or ok(p))
        return sorted(cand, key=lambda x: x[0])[:k]

    def _all_points(self):      #Collects every hospital from every leaf node
        out = []
        def go(n):
            if not n: return
            if n["pts"] is not None: out.extend(n["pts"]); return
            go(n["left"]); go(n["right"])
        go(self.root)
        return out

    def meta_info(self, total):
        return {
            "total_nodes": self.total_nodes, "leaf_nodes": self.leaf_count,
            "internal_nodes": self.total_nodes - self.leaf_count, "height": self.height,
            "avg_points_per_leaf": round(total / self.leaf_count, 2) if self.leaf_count else 0,
            "theoretical_height": math.ceil(math.log2(max(total / self.leaf_size, 1))),
        }

# ── Load & build (cached) ─────────────────────────────────────────────────────

ACRONYMS = {
    "aiims", "phc", "chc", "uhc", "esi", "esic", "ent", "icu", "dh", "rh", "mch",
    "gh", "inhs", "sdh", "ah", "dnb", "opd", "tb", "ayush", "nabh",
}

def format_name(name):
    """Capitalizes the first letter of each word while preserving standard acronyms."""
    words = name.split()
    res = []
    for w in words:
        bare = re.sub(r"[^a-zA-Z0-9]", "", w).lower()
        if bare in ACRONYMS:
            res.append(w.upper())
        elif (w.isupper() and len(w) > 1) or w.islower():
            res.append(w.capitalize())
        else:
            res.append(w[0].upper() + w[1:] if len(w) > 0 else w)
    return " ".join(res)

@st.cache_resource(show_spinner=False)
def load_and_build(csv_file, leaf_size):
    with open(csv_file, encoding="utf-8") as f:
        hospitals = [{
            "name": format_name(r["name"]), "lat": float(r["latitude"]), "lon": float(r["longitude"]),
            "spec": r["speciality"], "beds": int(r["beds"]),
            "emergency": r["emergency"].strip().lower() == "true",
            "city": r.get("city", ""), "state": r.get("state", ""),
        } for r in csv.DictReader(f)]
    t0 = time.perf_counter()
    tree = BallTree(hospitals, leaf_size)
    return tree, hospitals, time.perf_counter() - t0

# ── Prompt parser ─────────────────────────────────────────────────────────────

SPEC_KEYWORDS = {
    "cardiac": "Cardiac", "heart": "Cardiac", "neuro": "Neurology", "ortho": "Orthopaedic",
    "bone": "Orthopaedic", "child": "Paediatric", "paediatric": "Paediatric", "pediatric": "Paediatric",
    "cancer": "Oncology", "oncology": "Oncology", "maternity": "Maternity", "eye": "Eye & ENT",
    "ent": "Eye & ENT", "trauma": "Trauma & Emergency", "emergency": "Trauma & Emergency",
    "skin": "Dermatology", "urology": "Urology", "kidney": "Nephrology", "nephrology": "Nephrology",
    "lung": "Pulmonology", "pulmonology": "Pulmonology", "gastro": "Gastroenterology",
}

def resolve_place(place_name):
    if not place_name:
        return None
    p = place_name.strip().lower()
    
    # 1. Exact match in database
    if p in ALL_DISTRICTS:
        return place_name.title(), ALL_DISTRICTS[p]
        
    # 2. Substring match
    for key, coords in ALL_DISTRICTS.items():
        if key in p or p in key:
            if len(key) >= 4:
                return key.title(), coords

    # 3. Fuzzy matching for typos (e.g. "pantheerankvu" -> "Pantheerankavu")
    import difflib
    close = difflib.get_close_matches(p, ALL_DISTRICTS.keys(), n=1, cutoff=0.72)
    if close:
        matched = close[0]
        return matched.title(), ALL_DISTRICTS[matched]

    # 4. Live OpenStreetMap Nominatim geocoding (works for any village/town across India)
    try:
        import urllib.request, urllib.parse, json
        url = f"https://nominatim.openstreetmap.org/search?q={urllib.parse.quote(place_name)}+India&format=json&limit=1"
        req = urllib.request.Request(url, headers={"User-Agent": "HospiFind-Search/1.0 (contact: athulmanoj760@gmail.com)"})
        with urllib.request.urlopen(req, timeout=2.0) as resp:
            data = json.loads(resp.read().decode())
            if data and len(data) > 0:
                display = data[0].get("display_name", place_name.title()).split(",")[0]
                return display, (float(data[0]["lat"]), float(data[0]["lon"]))
    except Exception:
        pass

    return None

def parse_prompt(text):
    t = text.lower()
    res = {"city": None, "qlat": None, "qlon": None, "radius": None, "k": None, "spec": None,
           "emergency": False, "mode": "range"}
    
    # Check known districts/cities across India
    for key in sorted(ALL_DISTRICTS.keys(), key=len, reverse=True):
        if len(key) >= 4 and re.search(rf"\b{re.escape(key)}\b", t):
            res["city"] = key.title()
            res["qlat"], res["qlon"] = ALL_DISTRICTS[key]
            break
            
    # 2. Check preposition patterns if not matched directly
    if not res["city"]:
        patterns = [
            r"(?:in|near|around|at|of)\s+([a-zA-Z\s]{3,30}?)(?:\s+(?:within|\d+|km|emergency|hospital|speciality|best|top)|\s*$)",
            r"([a-zA-Z]{3,25})\s+hospitals?",
        ]
        for pat in patterns:
            if m := re.search(pat, t):
                cand = m.group(1).strip()
                if cand not in ("emergency", "cardiac", "neuro", "ortho", "general", "pediatric", "paediatric", "nearest", "closest"):
                    match = resolve_place(cand)
                    if match:
                        res["city"], (res["qlat"], res["qlon"]) = match
                        break

    # 3. Direct place name fallback (if user simply types a place name like "Pantheerankavu")
    if not res["city"]:
        clean_cand = re.sub(r"\b(hospital|hospitals|emergency|nearest|closest|top|\d+|km|within)\b", "", t).strip()
        if len(clean_cand) >= 3:
            match = resolve_place(clean_cand)
            if match:
                res["city"], (res["qlat"], res["qlon"]) = match

    if m := re.search(r"(\d+(?:\.\d+)?)\s*km", t):
        res["radius"] = float(m.group(1))
    if m := (re.search(r"(?:top|nearest|closest)\s*(\d+)", t)
             or re.search(r"(\d+)\s*(?:nearest|closest)", t)):
        res["k"], res["mode"] = int(m.group(1)), "knn"
    elif "nearest" in t or "closest" in t:
        res["mode"] = "nn"
    for kw, spec in SPEC_KEYWORDS.items():
        if kw in t:
            res["spec"] = spec
            break
    res["emergency"] = any(w in t for w in ["emergency", "er ", "24x7", "24/7"])
    return res

# ── Page setup + theme ────────────────────────────────────────────────────────

st.set_page_config(page_title="HospiFind", page_icon="🩺", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;600;700&family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500;600&display=swap');
:root {
    --bg:#0B1320; --panel:#101B2D; --panel2:#0E1726; --line:#1E2C42;
    --teal:#2DD4BF; --teal-dim:rgba(45,212,191,.14); --amber:#F5A623; --amber-dim:rgba(245,166,35,.14);
    --hi:#EAF1F8; --mid:#9FB1C9; --low:#5E7088;
}
html, body, [class*="css"] { font-family:'IBM Plex Sans',sans-serif; }
.stApp { background:var(--bg); }
section[data-testid="stSidebar"] { background:var(--panel2); border-right:1px solid var(--line); }
h1,h2,h3,h4 { font-family:'Space Grotesk',sans-serif !important; color:var(--hi) !important; letter-spacing:-.01em; }
h3 { font-size:1.05rem !important; font-weight:600 !important; text-transform:uppercase; letter-spacing:.06em; color:var(--mid) !important; }
.tg-mast { display:flex; align-items:center; gap:14px; padding:22px 0 6px; border-bottom:1px solid var(--line); margin-bottom:22px; }
.tg-mark { width:46px; height:46px; border-radius:10px; background:linear-gradient(145deg,var(--teal-dim),transparent);
           border:1px solid rgba(45,212,191,.35); display:flex; align-items:center; justify-content:center; font-size:22px; }
.tg-mast h1 { font-size:1.6rem !important; margin:0 !important; }
.tg-sub { font-family:'IBM Plex Mono',monospace; font-size:.78rem; color:var(--low); margin-top:2px; }
.tg-dot { display:inline-block; width:7px; height:7px; border-radius:50%; background:var(--teal); margin-right:6px;
          animation: pulse 2s infinite; }
@keyframes pulse { 0%{box-shadow:0 0 0 0 rgba(45,212,191,.55);} 70%{box-shadow:0 0 0 7px rgba(45,212,191,0);} 100%{box-shadow:0 0 0 0 rgba(45,212,191,0);} }
.tg-eyebrow { font-family:'IBM Plex Mono',monospace; font-size:.72rem; color:var(--teal); text-transform:uppercase; letter-spacing:.12em; }
div[data-testid="stTextInput"] input { background:var(--panel) !important; border:1px solid var(--line) !important; border-radius:10px !important;
    color:var(--hi) !important; font-family:'IBM Plex Mono',monospace !important; padding:13px 16px !important; }
div[data-testid="stTextInput"] input:focus { border-color:var(--teal) !important; box-shadow:0 0 0 3px var(--teal-dim) !important; }
div[data-testid="stMetric"] { background:var(--panel); border:1px solid var(--line); border-radius:12px; padding:14px 16px 12px; }
div[data-testid="stMetric"] label { font-family:'IBM Plex Mono',monospace !important; font-size:.68rem !important; text-transform:uppercase; color:var(--low) !important; }
div[data-testid="stMetricValue"] { font-family:'Space Grotesk',sans-serif !important; color:var(--hi) !important; font-size:1.5rem !important; }
div[data-testid="stVerticalBlockBorderWrapper"] { background:var(--panel); border:1px solid var(--line) !important; border-radius:12px; }
div[data-testid="stVerticalBlockBorderWrapper"]:hover { border-color:rgba(45,212,191,.4) !important; }
.stButton button, .stFormSubmitButton button { background:var(--teal) !important; color:#06201C !important; border:none !important;
    border-radius:8px !important; font-family:'Space Grotesk',sans-serif !important; font-weight:600 !important; }
.stButton button:hover, .stFormSubmitButton button:hover { background:#3FE0CB !important; }
.tg-rank { display:inline-flex; align-items:center; justify-content:center; width:28px; height:28px; border-radius:7px;
    background:var(--teal-dim); color:var(--teal); font-family:'IBM Plex Mono',monospace; font-size:.78rem; font-weight:600;
    border:1px solid rgba(45,212,191,.3); }
.tg-pill { display:inline-flex; align-items:center; gap:5px; font-family:'IBM Plex Mono',monospace; font-size:.72rem;
    padding:3px 9px; border-radius:999px; background:var(--panel2); color:var(--mid); border:1px solid var(--line); }
.tg-pill.er { background:var(--amber-dim); color:var(--amber); border-color:rgba(245,166,35,.35); }
.tg-dist { font-family:'IBM Plex Mono',monospace; font-weight:600; color:var(--teal); font-size:.95rem; }
.tg-pass { background:var(--teal-dim); color:var(--teal); border:1px solid rgba(45,212,191,.35); }
.tg-fail { background:rgba(239,68,68,.12); color:#F87171; border:1px solid rgba(239,68,68,.35); }
.tg-pass, .tg-fail { display:inline-flex; gap:6px; padding:5px 12px; border-radius:8px; font-family:'IBM Plex Mono',monospace; font-size:.8rem; font-weight:600; }
.tg-telemetry { background:var(--panel); border:1px solid var(--line); border-left:3px solid var(--teal); border-radius:10px; padding:10px 14px; margin:10px 0 12px 0; }
.tg-telemetry-head { display:flex; align-items:center; justify-content:space-between; margin-bottom:4px; }
.tg-telemetry-tag { font-family:'IBM Plex Mono',monospace; font-size:0.65rem; color:var(--low); text-transform:uppercase; letter-spacing:0.1em; font-weight:600; }
.tg-telemetry-status { display:inline-flex; align-items:center; gap:5px; font-family:'IBM Plex Mono',monospace; font-size:0.65rem; color:var(--teal); font-weight:600; }
.tg-telemetry-dot { width:6px; height:6px; border-radius:50%; background:var(--teal); box-shadow:0 0 6px var(--teal); display:inline-block; }
.tg-telemetry-name { font-family:'Space Grotesk',sans-serif; font-size:1.0rem; font-weight:600; color:var(--hi); line-height:1.25; }
.tg-telemetry-coords { font-family:'IBM Plex Mono',monospace; font-size:0.72rem; color:var(--mid); margin-top:3px; }
div[data-testid="stExpander"], div[data-testid="stForm"] { background:var(--panel); border:1px solid var(--line) !important; border-radius:10px; }
hr { border-color:var(--line) !important; }
.stCaption, [data-testid="stCaptionContainer"] { color:var(--low) !important; }
</style>
""", unsafe_allow_html=True)

def pill(text, er=False):
    return f'<span class="tg-pill{" er" if er else ""}">{text}</span>'

def render_telemetry_badge(location_name, lat, lon, status="LOCKED"):
    st.markdown(f"""
<div class="tg-telemetry">
  <div class="tg-telemetry-head">
    <span class="tg-telemetry-tag">ORIGIN TARGET</span>
    <span class="tg-telemetry-status"><span class="tg-telemetry-dot"></span>{status}</span>
  </div>
  <div class="tg-telemetry-name">{location_name}</div>
  <div class="tg-telemetry-coords">LAT {lat:.4f}° &nbsp;·&nbsp; LON {lon:.4f}°</div>
</div>
""", unsafe_allow_html=True)

def render_telemetry_warning(message):
    st.markdown(f"""
<div class="tg-telemetry" style="border-left-color: #F87171;">
  <div class="tg-telemetry-head">
    <span class="tg-telemetry-tag">ORIGIN TARGET</span>
    <span class="tg-telemetry-status" style="color: #F87171;"><span class="tg-telemetry-dot" style="background: #F87171; box-shadow: 0 0 6px #F87171;"></span>NOT RESOLVED</span>
  </div>
  <div class="tg-telemetry-coords" style="color: #F87171;">{message}</div>
</div>
""", unsafe_allow_html=True)

def place(h):
    """City/state label; real OSM data only tags these sometimes."""
    return ", ".join(p for p in (h["city"].strip(), h["state"].strip()) if p)

st.markdown("""
<div class="tg-mast">
  <div class="tg-mark">🩺</div>
  <div>
    <h1>HospiFind</h1>
    <div class="tg-sub"><span class="tg-dot"></span>BALL TREE ENGINE &nbsp;·&nbsp; REAL OSM FACILITIES &nbsp;·&nbsp; INDIA</div>
  </div>
</div>
""", unsafe_allow_html=True)

CSV_FILE = "india_hospitals_real.csv"
DATA_SOURCE = "Real data · © OpenStreetMap contributors (ODbL)"
if not os.path.exists(CSV_FILE):
    st.error(f"Dataset '{CSV_FILE}' not found. Run 'python ingest_real_data.py' to fetch real hospital data.")
    st.stop()

# ── Prompt UX ──────────────────────────────────────────────────────────────────

st.markdown('<div class="tg-eyebrow">⌁ NATURAL LANGUAGE QUERY</div>', unsafe_allow_html=True)
prompt = st.text_input("prompt", label_visibility="collapsed",
    placeholder='Try: "3 nearest cardiac hospitals near Mumbai" or "emergency hospitals within 8 km of Delhi"')
parsed = parse_prompt(prompt) if prompt else {}

# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown('<div class="tg-eyebrow">⚙ CONSOLE</div>', unsafe_allow_html=True)
    st.markdown("### Search Controls")
    st.divider()

    origin_type = st.radio("Origin Selection", ["Search Any Place", "District / State", "Current Location", "Custom Coordinates"],
                           horizontal=False)

    if origin_type == "Search Any Place":
        default_val = parsed.get("city") or ""
        place_input = st.text_input("Enter any place, town, or locality in India:", value=default_val,
                                    placeholder="e.g. Kozhikode, Mumbai, Kakkanad, Connaught Place...")
        if place_input.strip():
            match = resolve_place(place_input.strip())
            if match:
                city, (qlat, qlon) = match
                render_telemetry_badge(city, qlat, qlon, "LOCKED")
            else:
                render_telemetry_warning(f"Could not pinpoint '{place_input}'. Try adding district name.")
                qlat, qlon = None, None
                city = place_input
        else:
            qlat, qlon = None, None
            city = None
    elif origin_type == "Custom Coordinates":
        qlat = st.number_input("Latitude", value=11.0510, format="%.4f")
        qlon = st.number_input("Longitude", value=76.0711, format="%.4f")
        city = "Custom Origin"
        render_telemetry_badge("Custom Coordinates", qlat, qlon, "MANUAL")
    elif origin_type == "Current Location":
        loc = streamlit_geolocation()
        if loc and loc.get("latitude"):
            qlat, qlon = loc["latitude"], loc["longitude"]
            city = "Current Location"
            render_telemetry_badge("Current Location", qlat, qlon, "GPS SYNCED")
        else:
            render_telemetry_warning("Awaiting GPS location detection. Click the button above, or select Search Any Place.")
            st.stop()
    else:
        # Determine default state and district
        default_state = "Kerala"
        default_district = "Malappuram"
        if parsed.get("city"):
            p_low = parsed["city"].lower()
            for s, dists in DISTRICTS_BY_STATE.items():
                for d_name in dists:
                    if p_low in d_name.lower():
                        default_state, default_district = s, d_name
                        break
        
        state_names = list(DISTRICTS_BY_STATE.keys())
        state = st.selectbox("State / Region", state_names, 
                             index=state_names.index(default_state) if default_state in state_names else 0)
        
        districts_in_state = DISTRICTS_BY_STATE[state]
        dist_names = list(districts_in_state.keys())
        dist_idx = dist_names.index(default_district) if default_district in dist_names else 0
        district = st.selectbox("District / City", dist_names, index=dist_idx)
        
        qlat, qlon = districts_in_state[district]
        city = district
        render_telemetry_badge(district, qlat, qlon, "LOCKED")

    mode = st.radio("Search mode", ["Range search", "Nearest (NN)", "k-Nearest (k-NN)"],
                    index={"range":0,"nn":1,"knn":2}.get(parsed.get("mode"), 0))

    radius, k_val = parsed.get("radius") or 10.0, parsed.get("k") or 5
    if mode == "Range search":
        radius = st.number_input("Search radius (km)", 1.0, 500.0, float(radius), 1.0)
    elif mode == "k-Nearest (k-NN)":
        k_val = st.slider("k (hospitals)", 1, 20, int(k_val))

    st.divider()
    st.markdown('<div class="tg-eyebrow">⏷ FILTERS</div>', unsafe_allow_html=True)
    er_only = st.toggle("Emergency dept only", value=parsed.get("emergency", False))
    min_beds = st.number_input("Minimum beds", 0, 3000, 0, 1)
    specs = ["All","General","Multi-speciality","Cardiac","Neurology","Orthopaedic","Paediatric",
              "Oncology","Maternity","Eye & ENT","Trauma & Emergency","Dermatology","Urology",
              "Gastroenterology","Pulmonology","Nephrology"]
    spec = st.selectbox("Speciality", specs, index=specs.index(parsed["spec"]) if parsed.get("spec") in specs else 0)

    with st.expander("Advanced settings"):
        leaf_size = st.slider("Tree leaf size", 10, 50, 20)
        map_limit = st.slider("Max markers on map", 500, 5000, 1000, 500)

# A city named in the prompt moves the origin — but an explicit manual
# choice (Current Location / Custom) always wins, so leftover prompt text
# can never silently search a different place than the one you picked.
if parsed.get("qlat") and origin_type not in ("Current Location", "Custom Coordinates"):
    qlat, qlon = parsed["qlat"], parsed["qlon"]
    city = parsed.get("city", city)

# ── Build tree & search ───────────────────────────────────────────────────────

with st.spinner(f"Loading {CSV_FILE} and building Ball Tree..."):
    tree, all_hospitals, build_s = load_and_build(CSV_FILE, leaf_size)
TOTAL = len(all_hospitals)

if qlat is None or qlon is None:
    st.markdown(f'<div class="tg-pass" style="background:var(--panel2); border-color:var(--line);">● ENGINE READY &nbsp;·&nbsp; {TOTAL:,} REAL HEALTHCARE FACILITIES INDEXED</div>', unsafe_allow_html=True)
    st.write("")
    st.markdown("""
<div style="background:var(--panel); border:1px solid var(--line); border-radius:12px; padding:36px 28px; text-align:center; margin-top:16px;">
  <div style="font-size:2.4rem; margin-bottom:10px;">🩺</div>
  <div style="font-family:'Space Grotesk',sans-serif; font-size:1.35rem; font-weight:700; color:var(--hi);">Ready to Search</div>
  <div style="font-family:'IBM Plex Sans',sans-serif; font-size:0.92rem; color:var(--mid); margin:8px auto 18px; max-width:540px;">
    Enter a town, locality, or district in the <b>search bar above</b> or in the <b>sidebar</b> to locate nearby hospitals with straight-line distance telemetry.
  </div>
  <div style="display:inline-flex; gap:10px; flex-wrap:wrap; justify-content:center;">
    <span class="tg-pill">🔍 "Hospitals in Kozhikode"</span>
    <span class="tg-pill">🔍 "Emergency hospitals near Aluva"</span>
    <span class="tg-pill">🔍 "3 nearest cardiac hospitals in Mumbai"</span>
    <span class="tg-pill">🔍 "Kakkanad"</span>
  </div>
</div>
""", unsafe_allow_html=True)
    st.stop()

st.markdown(f'<div class="tg-pass">● ENGINE READY &nbsp;·&nbsp; {TOTAL:,} RECORDS &nbsp;·&nbsp; BUILT IN {build_s:.2f}s</div>', unsafe_allow_html=True)
st.caption(f"📍 Searching from: {city} · ({qlat:.4f}, {qlon:.4f})")
st.caption(DATA_SOURCE)
st.write("")

RUNS = 5
mode_key = {"Range search": "range", "Nearest (NN)": "nn", "k-Nearest (k-NN)": "knn"}[mode]

# Filters run INSIDE the tree traversal, so "3 nearest cardiac hospitals"
# returns the 3 nearest hospitals that ARE cardiac — not 3 nearest of any
# kind with cardiac ones filtered out afterwards (which could yield 0).
def keep(h):
    if er_only and not h["emergency"]:
        return False
    if spec != "All" and h["spec"] != spec:
        return False
    if min_beds and h["beds"] < min_beds:
        return False
    return True

if mode_key == "range":
    t0 = time.perf_counter()
    for _ in range(RUNS): results = tree.range_search(qlat, qlon, radius, keep)
    bt_us = (time.perf_counter() - t0) / RUNS * 1e6
    t0 = time.perf_counter(); bf_results = tree.brute_force_range(qlat, qlon, radius, keep); bf_us = (time.perf_counter()-t0)*1e6
    search_label = f"within {radius} km"
elif mode_key == "nn":
    t0 = time.perf_counter()
    for _ in range(RUNS): pt, d = tree.nearest(qlat, qlon, keep)
    bt_us = (time.perf_counter() - t0) / RUNS * 1e6
    results = [(d, pt)] if pt is not None else []
    t0 = time.perf_counter(); bf_results = tree.brute_force_knn(qlat, qlon, 1, keep); bf_us = (time.perf_counter()-t0)*1e6
    search_label = "nearest hospital (NN)"
else:
    t0 = time.perf_counter()
    for _ in range(RUNS): results = tree.knn(qlat, qlon, k_val, keep)
    bt_us = (time.perf_counter() - t0) / RUNS * 1e6
    t0 = time.perf_counter(); bf_results = tree.brute_force_knn(qlat, qlon, k_val, keep); bf_us = (time.perf_counter()-t0)*1e6
    search_label = f"top {k_val} nearest (k-NN)"

speedup = bf_us / bt_us if bt_us > 0 else 1

# Validate the filtered tree output against a filtered brute-force scan.
raw_bt = {h["name"] for _, h in results}
raw_bf = {h["name"] for _, h in bf_results}
matches = raw_bt == raw_bf
match_pct = len(raw_bt & raw_bf) / len(raw_bf) * 100 if raw_bf else 100.0

found_names = set(raw_bt)

meta = tree.meta_info(TOTAL)

# ── Analysis panels ────────────────────────────────────────────────────────────

st.markdown('<div class="tg-eyebrow">◷ PERFORMANCE</div>', unsafe_allow_html=True)
st.markdown("### Search Performance")
c1, c2, c3 = st.columns(3)
c1.metric("Ball Tree time", f"{bt_us:.0f} µs", help=f"Average over {RUNS} runs")
c2.metric("Brute Force time", f"{bf_us:.0f} µs")
c3.metric("Speedup", f"{speedup:.1f}×", delta="Ball Tree faster" if speedup >= 1 else "Brute force faster here")

st.write("")
st.markdown('<div class="tg-eyebrow">✓ FORMAL VALIDATION</div>', unsafe_allow_html=True)
st.markdown("### Result Validation")
st.caption("Ball Tree output checked against an exhaustive brute-force scan — treated as ground truth.")
v1, v2 = st.columns(2)
v1.markdown(f'<div class="tg-{"pass" if matches else "fail"}">{"PASS ✓" if matches else "FAIL ✕"}</div>', unsafe_allow_html=True)
v2.metric("Overlap with ground truth", f"{match_pct:.1f}%")

st.write("")
st.markdown('<div class="tg-eyebrow">⌬ STRUCTURE</div>', unsafe_allow_html=True)
st.markdown("### Ball Tree Meta Information")
m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("Total nodes", f"{meta['total_nodes']:,}")
m2.metric("Leaf nodes", f"{meta['leaf_nodes']:,}")
m3.metric("Tree height", meta["height"])
m4.metric("Avg pts/leaf", meta["avg_points_per_leaf"])
m5.metric("Theoretical height", meta["theoretical_height"], help="log₂(n / leaf_size)")

with st.expander("Comparison with online recommendation systems"):
    st.markdown("""
| Aspect | This implementation | Google Maps / Practo style |
|---|---|---|
| Distance | Haversine (straight-line) | Road-network / driving time |
| Structure | Ball Tree (custom) | Proprietary spatial index + live traffic |
| Ranking | Pure distance | Distance + ratings + ads |
| Freshness | Static CSV | Live, crowd-updated |

Straight-line "nearest" and driving-time "nearest" can legitimately differ — not a bug.
""")

st.divider()

# ── Map + Results ─────────────────────────────────────────────────────────────

left, right = st.columns([3, 2])

with left:
    st.markdown('<div class="tg-eyebrow">⊙ SCAN</div>', unsafe_allow_html=True)
    st.markdown("### Map")
    st.markdown(pill("● result").replace('tg-pill"', 'tg-pill" style="color:#F5A623;border-color:rgba(245,166,35,.35);"')
                + "&nbsp;" + pill("● other nearby") + "&nbsp;"
                + pill("📍 origin").replace('tg-pill"', 'tg-pill" style="color:#F87171;border-color:rgba(248,113,113,.35);"'),
                unsafe_allow_html=True)
    st.write("")

    m = folium.Map(location=[qlat, qlon], zoom_start=11, tiles="OpenStreetMap")
    if mode_key == "range":
        folium.Circle([qlat, qlon], radius=radius*1000, color="#2DD4BF", fill=True, fill_opacity=0.05, weight=1.5, dash_array="6").add_to(m)

    found_cl = MarkerCluster(name="Result hospitals").add_to(m)
    for d, h in results[:map_limit]:
        folium.CircleMarker([h["lat"], h["lon"]], radius=8, color="#F5A623", fill=True, fill_opacity=0.9,
            tooltip=h["name"], popup=folium.Popup(
                f"<b>{h['name']}</b><br>{h['spec']}"
                f"{('<br>Beds: ' + str(h['beds'])) if h['beds'] else ''}<br>"
                f"{'🚨 ER' if h['emergency'] else 'No ER listed'}"
                f"{('<br>' + place(h)) if place(h) else ''}<br>{d:.2f} km (Haversine)", max_width=230)
        ).add_to(found_cl)

    other_cl = MarkerCluster(name="Other nearby hospitals").add_to(m)
    for d, h in tree.range_search(qlat, qlon, radius if mode_key == "range" else 25)[:map_limit]:
        if h["name"] not in found_names:
            folium.CircleMarker([h["lat"], h["lon"]], radius=5, color="#2DD4BF", fill=True, fill_opacity=0.45,                    tooltip=h["name"], popup=folium.Popup(
                        f"<b>{h['name']}</b><br>{h['spec']}"
                        f"{('<br>' + place(h)) if place(h) else ''}<br>{d:.2f} km (Haversine)", max_width=230)
            ).add_to(other_cl)

    folium.Marker([qlat, qlon], popup="Your location", icon=folium.Icon(color="red", icon="user", prefix="glyphicon")).add_to(m)
    folium.LayerControl().add_to(m)
    data = st_folium(m, width="100%", height=520, key="map")
    if data and data.get("last_clicked"):
        c = data["last_clicked"]
        st.info(f"Clicked: ({c['lat']:.4f}, {c['lng']:.4f}) — select Custom city and paste here")

with right:
    st.markdown('<div class="tg-eyebrow">≡ RESULTS</div>', unsafe_allow_html=True)
    st.markdown(f"### {search_label}")
    st.caption("Straight-line radial distance calculated via Haversine metric (Earth R = 6,371 km).")
    c1, c2, c3 = st.columns(3)
    c1.metric("Found", f"{len(results):,}")
    c2.metric("Total DB", f"{TOTAL:,}")
    c3.metric("Mode", mode.split(" ")[0])
    st.write("")

    if not results:
        st.warning("No hospitals found. Try a larger radius, different mode, or fewer filters.")
    else:
        if len(results) > 50:
            st.caption(f"Showing top 50 of {len(results):,} results")
        for rank, (dist, h) in enumerate(results[:50], 1):
            with st.container(border=True):
                rc1, rc2 = st.columns([0.5, 5.5])
                rc1.markdown(f'<div class="tg-rank">{rank:02d}</div>', unsafe_allow_html=True)
                with rc2:
                    st.markdown(f"**{h['name']}** {pill('🚨 ER', er=True) if h['emergency'] else ''}", unsafe_allow_html=True)
                    pills = pill(h["spec"])
                    if h["beds"]:
                        pills += f'&nbsp;{pill(str(h["beds"]) + " beds")}'
                    if place(h):
                        pills += f'&nbsp;{pill(place(h))}'
                    line = f'{pills}&nbsp;&nbsp;<span class="tg-dist">{dist:.2f} km <span style="font-size:0.68rem; color:var(--low); font-weight:normal;">(Haversine)</span></span>'
                    st.markdown(line, unsafe_allow_html=True)
