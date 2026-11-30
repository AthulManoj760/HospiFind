"""
HospiFind — Ball Tree Range + NN/kNN Search
Real hospitals across India (OpenStreetMap). Run: python -m streamlit run app.py
Requires: india_hospitals_real.csv (generate with: python ingest_real_data.py).

Data: © OpenStreetMap contributors, licensed ODbL 1.0.
"""

import math, csv, os, time, re, heapq, base64, html
from PIL import Image
import streamlit as st
import folium
from branca.element import Element
from folium.plugins import MarkerCluster
from streamlit_folium import st_folium
from streamlit_geolocation import streamlit_geolocation
import importlib
import districts
importlib.reload(districts)
from districts import DISTRICTS_BY_STATE, ALL_DISTRICTS

# Direct guarantee for essential regional centroids and aliases
REGIONAL_CENTROIDS = {
    "sulthan bathery": (11.6587, 76.2638),
    "sulthan's bathery": (11.6587, 76.2638),
    "sulthans bathery": (11.6587, 76.2638),
    "sultan bathery": (11.6587, 76.2638),
    "sultan batheri": (11.6587, 76.2638),
    "sulthan batheri": (11.6587, 76.2638),
    "sultan battery": (11.6587, 76.2638),
    "bathery": (11.6587, 76.2638),
    "kalpetta": (11.6050, 76.0830),
    "mananthavady": (11.8025, 76.0034),
    "meppadi": (11.5516, 76.1264),
    "vythiri": (11.5513, 76.0416),
}
ALL_DISTRICTS.update(REGIONAL_CENTROIDS)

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
        clat = sum(p["lat"] for p in pts) / len(pts)        # AVG Latitude
        clon = sum(p["lon"] for p in pts) / len(pts)        # AVG Longitude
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
        tie = 0
        def go(n):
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

    def _all_points(self):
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

def safe_map_text(val):
    """Sanitize strings for Folium/Leaflet JS template literals and tooltips."""
    if not val:
        return ""
    # Strip dangerous JS template characters (` and ${) and backslashes
    clean = str(val).replace("`", "'").replace("\\", "/").replace("${", "$ {")
    return clean.strip()

def safe_map_html(val):
    """Sanitize and HTML-escape strings for Folium popups and card labels."""
    return html.escape(safe_map_text(val), quote=True)

def format_name(name):
    """Capitalizes the first letter of each word while preserving standard acronyms."""
    name = (name or "").replace("`", "'").strip()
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
            "spec": safe_map_text(r["speciality"]), "beds": int(r["beds"]),
            "emergency": r["emergency"].strip().lower() == "true",
            "city": safe_map_text(r.get("city", "")), "state": safe_map_text(r.get("state", "")),
        } for r in csv.DictReader(f)]
    t0 = time.perf_counter()
    tree = BallTree(hospitals, leaf_size)
    return tree, hospitals, time.perf_counter() - t0

# ── Prompt parser ─────────────────────────────────────────────────────────────

SPEC_KEYWORDS = {
    "cardiac": "Cardiac", "cardiology": "Cardiac", "heart": "Cardiac",
    "neuro": "Neurology", "neurology": "Neurology",
    "ortho": "Orthopaedic", "orthopaedic": "Orthopaedic", "orthopedics": "Orthopaedic", "bone": "Orthopaedic",
    "child": "Paediatric", "paediatric": "Paediatric", "pediatric": "Paediatric", "pediatrics": "Paediatric",
    "cancer": "Oncology", "oncology": "Oncology",
    "maternity": "Maternity", "obstetrics": "Maternity",
    "eye": "Eye & ENT", "ent": "Eye & ENT", "ophthalmology": "Eye & ENT",
    "trauma": "Trauma & Emergency", "emergency": "Trauma & Emergency",
    "skin": "Dermatology", "dermatology": "Dermatology",
    "urology": "Urology",
    "kidney": "Nephrology", "nephrology": "Nephrology",
    "lung": "Pulmonology", "pulmonology": "Pulmonology",
    "gastro": "Gastroenterology", "gastroenterology": "Gastroenterology",
}

def get_place_suggestions(place_query, n=4):
    """Returns places sharing high letter and token similarity with the searched place."""
    if not place_query:
        return []
    import difflib, re
    q = place_query.strip().lower()
    q_clean = re.sub(r"[^a-z0-9\s]", "", q)
    q_words = [w for w in q_clean.split() if w not in ("hospital", "hospitals", "near", "in", "at", "around", "emergency", "best", "top")]
    if not q_words:
        q_words = q_clean.split()

    candidates = {}
    for k, coords in ALL_DISTRICTS.items():
        if len(k) >= 3 and "(" not in k and not k.isupper():
            title_name = k.title()
            if title_name not in candidates:
                candidates[title_name] = (k.lower(), coords)

    scored = []
    for title_name, (c_lower, coords) in candidates.items():
        if c_lower == q:
            continue
        c_clean = re.sub(r"[^a-z0-9\s]", "", c_lower)
        c_words = [w for w in c_clean.split() if w not in ("hospital", "hospitals", "district", "city")]
        if not c_words:
            c_words = c_clean.split()
            
        full_ratio = difflib.SequenceMatcher(None, q_clean, c_clean).ratio()
        
        if len(q_words) > 1:
            # Multi-word query (e.g. "sultan batheri"): every query word must match a candidate word
            word_matches = []
            for qw in q_words:
                best_w = max((difflib.SequenceMatcher(None, qw, cw).ratio() for cw in c_words), default=0.0)
                word_matches.append(best_w)
            
            min_word_match = min(word_matches)
            avg_word_match = sum(word_matches) / len(word_matches)
            
            # Reject candidates missing words from query
            if min_word_match < 0.48 and full_ratio < 0.65:
                continue
            token_score = avg_word_match
        else:
            qw = q_words[0]
            token_score = max((difflib.SequenceMatcher(None, qw, cw).ratio() for cw in c_words), default=0.0)
            
        # Length penalty: candidate length cannot be drastically different
        len_ratio = min(len(q_clean), len(c_clean)) / max(len(q_clean), len(c_clean), 1)
        if len_ratio < 0.55 and full_ratio < 0.70:
            continue
            
        bonus = 0.0
        if c_clean.startswith(q_clean) or q_clean.startswith(c_clean):
            bonus += 0.20
        elif any(cw.startswith(qw) or qw.startswith(cw) for qw in q_words for cw in c_words if len(qw) >= 3 and len(cw) >= 3):
            bonus += 0.12
            
        set_q = set(q_clean.replace(" ", ""))
        set_c = set(c_clean.replace(" ", ""))
        char_jaccard = len(set_q & set_c) / max(len(set_q | set_c), 1)
        
        final_score = (token_score * 0.45) + (full_ratio * 0.35) + (char_jaccard * 0.10) + (len_ratio * 0.10) + bonus
        
        if final_score >= 0.58:
            scored.append((final_score, title_name, coords))

    scored.sort(key=lambda x: x[0], reverse=True)
    
    seen_coords = set()
    seen_names = set()
    results = []
    for score, name, coords in scored:
        coord_key = (round(coords[0], 2), round(coords[1], 2))
        norm_name = re.sub(r"[^a-z0-9]", "", name.lower()).replace("h", "").replace("s", "")
        
        if coord_key in seen_coords or norm_name in seen_names:
            continue
        seen_coords.add(coord_key)
        seen_names.add(norm_name)
        results.append(name)
        if len(results) >= n:
            break

    return results

_GLOBAL_HOSPITALS = None
def get_hospitals_index():
    global _GLOBAL_HOSPITALS
    if _GLOBAL_HOSPITALS is None:
        _GLOBAL_HOSPITALS = []
        if os.path.exists("india_hospitals_real.csv"):
            try:
                with open("india_hospitals_real.csv", "r", encoding="utf-8") as f:
                    for row in csv.DictReader(f):
                        _GLOBAL_HOSPITALS.append({
                            "name": format_name(row.get("name", "")),
                            "lat": float(row.get("latitude", 0)),
                            "lon": float(row.get("longitude", 0)),
                            "city": safe_map_text(row.get("city", "")),
                            "state": safe_map_text(row.get("state", "")),
                            "spec": safe_map_text(row.get("speciality", "General")),
                            "emergency": str(row.get("emergency", "")).lower() in ("true", "1", "yes")
                        })
            except Exception:
                pass
    return _GLOBAL_HOSPITALS

def resolve_place(place_name):
    if not place_name:
        return None
    p = place_name.strip().lower()
    
    # 1. Exact match in database
    if p in ALL_DISTRICTS:
        return place_name.title(), ALL_DISTRICTS[p]
        
    # 2. Check known districts/cities with word-boundary or sorted by length
    for key in sorted(ALL_DISTRICTS.keys(), key=len, reverse=True):
        if len(key) >= 4 and (re.search(rf"\b{re.escape(key)}\b", p) or key == p):
            return key.title(), ALL_DISTRICTS[key]

    # 3. Fuzzy matching for minor typos (e.g. "pantheerankvu" -> "Pantheerankavu", "sulthan batheri" -> "Sulthan Bathery")
    import difflib
    close = difflib.get_close_matches(p, ALL_DISTRICTS.keys(), n=1, cutoff=0.72)
    if close:
        matched = close[0]
        return matched.title(), ALL_DISTRICTS[matched]

    # 4. Search Hospital names directly from 52,100 facility database
    # Handles: "Aster MIMS", "Baby Memorial Hospital", "Apollo", "AIIMS", "Fortis", etc.
    hosp_idx = get_hospitals_index()
    if hosp_idx:
        p_clean = re.sub(r"\b(hospital|hospitals|clinic|center|centre|near|in|at)\b", "", p).strip()
        if len(p_clean) < 3:
            p_clean = p
        # Exact hospital name match
        for h in hosp_idx:
            hn = h["name"].lower()
            if p == hn or p_clean == hn:
                return h["name"], (h["lat"], h["lon"])
        # Prefix hospital name match
        for h in hosp_idx:
            hn = h["name"].lower()
            if hn.startswith(p) or hn.startswith(p_clean):
                return h["name"], (h["lat"], h["lon"])
        # Substring hospital name match
        for h in hosp_idx:
            hn = h["name"].lower()
            if p in hn or (len(p_clean) >= 4 and p_clean in hn):
                return h["name"], (h["lat"], h["lon"])

    # 5. Live OpenStreetMap Nominatim geocoding (with timeout 3.5s and robust headers)
    try:
        import urllib.request, urllib.parse, json
        clean_q = re.sub(r"[^a-zA-Z0-9\s,]", "", place_name).strip()
        url = f"https://nominatim.openstreetmap.org/search?q={urllib.parse.quote(clean_q)}+India&format=json&limit=1"
        req = urllib.request.Request(url, headers={"User-Agent": "HospiFind-Geodesic-Radar/2.0 (health-search)"})
        with urllib.request.urlopen(req, timeout=3.5) as resp:
            data = json.loads(resp.read().decode())
            if data and len(data) > 0:
                display = data[0].get("display_name", place_name.title()).split(",")[0]
                return display, (float(data[0]["lat"]), float(data[0]["lon"]))
    except Exception:
        pass

    return None

def parse_prompt(text):
    t = text.lower()
    res = {
        "city": None, "qlat": None, "qlon": None, "radius": None, "k": None, "spec": None,
        "emergency": False, "mode": "range", "unresolved_place": None, "suggestions": []
    }
    
    # 1. Check known districts/cities across India directly in query (sorted by length)
    for key in sorted(ALL_DISTRICTS.keys(), key=len, reverse=True):
        if len(key) >= 4 and re.search(rf"\b{re.escape(key)}\b", t):
            res["city"] = key.title()
            res["qlat"], res["qlon"] = ALL_DISTRICTS[key]
            break
            
    # 2. Check preposition patterns if not matched directly
    cand_unresolved = None
    if not res["city"]:
        patterns = [
            r"(?:in|near|around|at|of)\s+([a-zA-Z\s]{3,35}?)(?:\s+(?:within|\d+|km|emergency|hospital|speciality|best|top)|\s*$)",
            r"([a-zA-Z\s]{3,30})\s+hospitals?",
        ]
        for pat in patterns:
            if m := re.search(pat, t):
                cand = m.group(1).strip()
                if cand not in ("emergency", "cardiac", "neuro", "ortho", "general", "pediatric", "paediatric", "nearest", "closest"):
                    match = resolve_place(cand)
                    if match:
                        res["city"], (res["qlat"], res["qlon"]) = match
                        break
                    else:
                        cand_unresolved = cand
                        break

    # 3. Direct place name or hospital name fallback
    if not res["city"]:
        clean_cand = re.sub(r"\b(within|\d+|km|emergency|nearest|closest|top|best)\b", "", t).strip()
        if len(clean_cand) >= 3 and clean_cand not in SPEC_KEYWORDS:
            match = resolve_place(clean_cand)
            if match:
                res["city"], (res["qlat"], res["qlon"]) = match
            else:
                if not cand_unresolved:
                    cand_unresolved = clean_cand

    if not res["city"] and cand_unresolved:
        res["unresolved_place"] = cand_unresolved.title()
        res["suggestions"] = get_place_suggestions(cand_unresolved)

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

# ── Brand Assets & Logo ────────────────────────────────────────────────────────

def load_logo_base64():
    if os.path.exists("hospifind_brand.png"):
        with open("hospifind_brand.png", "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")
    return ""

LOGO_B64 = load_logo_base64()

def load_favicon():
    for f in ["favicon.ico", "favicon.png"]:
        if os.path.exists(f):
            try:
                return Image.open(f)
            except Exception:
                return f
    return ":hospital:"

FAVICON = load_favicon()

# ── Page setup & Apple Health Dark Theme ──────────────────────────────────────

st.set_page_config(page_title="HospiFind · Spatial Healthcare Radar", page_icon=FAVICON, layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap');

:root {
    --bg-base: #000000;
    --bg-card: #1C1C1E;
    --bg-card-hover: #2C2C2E;
    --bg-card-secondary: #252528;
    --border-subtle: rgba(255, 255, 255, 0.08);
    --border-highlight: rgba(255, 255, 255, 0.16);
    --text-primary: #FFFFFF;
    --text-secondary: #8E8E93;
    --text-tertiary: #636366;
    
    /* Apple System Colors */
    --system-blue: #0A84FF;
    --system-blue-dim: rgba(10, 132, 255, 0.15);
    --system-red: #FF453A;
    --system-red-dim: rgba(255, 69, 58, 0.15);
    --system-green: #30D158;
    --system-green-dim: rgba(48, 209, 88, 0.15);
    --system-orange: #FF9F0A;
    --system-orange-dim: rgba(255, 159, 10, 0.15);
    --system-teal: #64D2FF;
    --system-teal-dim: rgba(100, 210, 255, 0.15);
    --system-pink: #FF375F;
}

html, body, [class*="css"] {
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", "Inter", sans-serif;
    -webkit-font-smoothing: antialiased;
}

.stApp {
    background-color: var(--bg-base) !important;
    color: var(--text-primary);
}

/* Sticky Map Column (Stays fixed while scrolling hospital list) */
@media (min-width: 768px) {
    div[data-testid="column"]:first-child {
        position: sticky !important;
        top: 1rem !important;
        align-self: flex-start !important;
        z-index: 5 !important;
    }
}

/* Sidebar Styling */
section[data-testid="stSidebar"] {
    background-color: #121214 !important;
    border-right: 1px solid var(--border-subtle) !important;
}

section[data-testid="stSidebar"] hr {
    border-color: var(--border-subtle) !important;
}

/* Typography */
h1, h2, h3, h4 {
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "Inter", sans-serif !important;
    font-weight: 700 !important;
    letter-spacing: -0.02em !important;
    color: var(--text-primary) !important;
}

/* Apple Health Masthead */
.ah-mast {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 16px 0 20px 0;
    margin-bottom: 20px;
    border-bottom: 1px solid var(--border-subtle);
}

.ah-brand-group {
    display: flex;
    align-items: center;
    gap: 16px;
}

.ah-brand-logo {
    height: 52px;
    width: auto;
    object-fit: contain;
    filter: drop-shadow(0 4px 14px rgba(255, 55, 95, 0.45));
    flex-shrink: 0;
}

.ah-icon-badge {
    width: 50px;
    height: 50px;
    border-radius: 14px;
    background: linear-gradient(135deg, #FF375F 0%, #FF2D55 100%);
    box-shadow: 0 4px 16px rgba(255, 55, 95, 0.35);
    display: flex;
    align-items: center;
    justify-content: center;
    color: white;
    flex-shrink: 0;
}

.ah-title {
    font-size: 1.85rem !important;
    font-weight: 800 !important;
    margin: 0 !important;
    letter-spacing: -0.03em !important;
    line-height: 1.15;
}

.ah-subtitle {
    font-size: 0.85rem;
    color: var(--text-secondary);
    margin-top: 4px;
    font-weight: 500;
}

.ah-stats-chips {
    display: flex;
    gap: 8px;
    align-items: center;
}

.ah-stat-chip {
    background: var(--bg-card);
    border: 1px solid var(--border-subtle);
    border-radius: 999px;
    padding: 5px 12px;
    font-size: 0.76rem;
    color: var(--text-secondary);
    font-weight: 600;
    display: inline-flex;
    align-items: center;
    gap: 6px;
}

.ah-stat-chip.active {
    color: var(--system-green);
    border-color: rgba(48, 209, 88, 0.25);
    background: var(--system-green-dim);
}

/* Pulsing Status Dot */
.ah-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: var(--system-green);
    display: inline-block;
    box-shadow: 0 0 8px var(--system-green);
    animation: ah-pulse 2s infinite ease-in-out;
}

@keyframes ah-pulse {
    0% { transform: scale(0.95); opacity: 0.8; }
    50% { transform: scale(1.2); opacity: 1; }
    100% { transform: scale(0.95); opacity: 0.8; }
}

/* ── Apple Health "Command Hub" Search Console ── */
div[data-testid="stTextInput"] {
    width: 100% !important;
    margin: 0 0 10px 0 !important;
    padding: 0 !important;
}

/* Reset outer wrapper */
div[data-testid="stTextInput"] > div {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    padding: 0 !important;
    margin: 0 !important;
    position: relative !important;
}

/* The Single, Unified Search Box Container */
div[data-testid="stTextInput"] div[data-testid="stTextInputRootElement"],
div[data-testid="stTextInput"] div[data-baseweb="input"],
div[data-testid="stTextInput"] > div > div:has(input),
div[data-testid="stTextInput"] div:has(> input) {
    background: #1C1C1E !important;
    border: 1.5px solid rgba(255, 255, 255, 0.18) !important;
    border-radius: 18px !important;
    height: 54px !important;
    min-height: 54px !important;
    max-height: 54px !important;
    padding: 0 18px !important;
    display: flex !important;
    align-items: center !important;
    position: relative !important;
    box-shadow: 0 6px 24px rgba(0, 0, 0, 0.55), inset 0 1px 0 rgba(255, 255, 255, 0.08) !important;
    transition: all 0.22s cubic-bezier(0.16, 1, 0.3, 1) !important;
    box-sizing: border-box !important;
}

div[data-testid="stTextInput"] div[data-testid="stTextInputRootElement"]:hover,
div[data-testid="stTextInput"] div[data-baseweb="input"]:hover,
div[data-testid="stTextInput"] > div > div:has(input):hover,
div[data-testid="stTextInput"] div:has(> input):hover {
    border-color: rgba(255, 255, 255, 0.35) !important;
    background: #242428 !important;
    box-shadow: 0 8px 32px rgba(0, 0, 0, 0.65), inset 0 1px 0 rgba(255, 255, 255, 0.12) !important;
}

div[data-testid="stTextInput"] div[data-testid="stTextInputRootElement"]:focus-within,
div[data-testid="stTextInput"] div[data-baseweb="input"]:focus-within,
div[data-testid="stTextInput"] > div > div:has(input):focus-within,
div[data-testid="stTextInput"] div:has(> input):focus-within,
div[data-testid="stTextInput"]:focus-within div[data-testid="stTextInputRootElement"] {
    border-color: var(--system-blue) !important;
    background: #26262B !important;
    box-shadow: 0 0 0 3.5px rgba(10, 132, 255, 0.32), 0 10px 38px rgba(0, 0, 0, 0.75) !important;
}

/* Strip inner base-input styling if present */
div[data-testid="stTextInput"] div[data-baseweb="base-input"] {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    height: 100% !important;
    width: 100% !important;
    display: flex !important;
    align-items: center !important;
    padding: 0 !important;
    margin: 0 !important;
}

/* Seamless text input inside container */
div[data-testid="stTextInput"] input {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    outline: none !important;
    height: 100% !important;
    width: 100% !important;
    padding: 0 145px 0 36px !important;
    margin: 0 !important;
    color: #FFFFFF !important;
    font-size: 1.02rem !important;
    font-weight: 500 !important;
    line-height: 54px !important;
    background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='20' height='20' viewBox='0 0 24 24' fill='none' stroke='%238E8E93' stroke-width='2.2' stroke-linecap='round' stroke-linejoin='round'%3E%3Ccircle cx='11' cy='11' r='8'/%3E%3Cline x1='21' y1='21' x2='16.65' y2='16.65'/%3E%3C/svg%3E") !important;
    background-repeat: no-repeat !important;
    background-position: 2px center !important;
    background-size: 20px 20px !important;
    box-sizing: border-box !important;
}

div[data-testid="stTextInput"]:focus-within input,
div[data-testid="stTextInput"] div[data-baseweb="input"]:focus-within input {
    background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='20' height='20' viewBox='0 0 24 24' fill='none' stroke='%230A84FF' stroke-width='2.4' stroke-linecap='round' stroke-linejoin='round'%3E%3Ccircle cx='11' cy='11' r='8'/%3E%3Cline x1='21' y1='21' x2='16.65' y2='16.65'/%3E%3C/svg%3E") !important;
}

/* Properly Aligned Streamlit Enter-To-Search Helper Badge */
div[data-testid="InputInstructions"] {
    position: absolute !important;
    top: 50% !important;
    bottom: auto !important;
    transform: translateY(-50%) !important;
    right: 14px !important;
    margin: 0 !important;
    padding: 4px 10px !important;
    background: rgba(255, 255, 255, 0.08) !important;
    border: 1px solid rgba(255, 255, 255, 0.14) !important;
    border-radius: 8px !important;
    font-family: -apple-system, BlinkMacSystemFont, 'SF Pro Text', 'Inter', sans-serif !important;
    font-size: 0.72rem !important;
    font-weight: 600 !important;
    color: var(--text-secondary) !important;
    letter-spacing: 0.02em !important;
    display: inline-flex !important;
    align-items: center !important;
    justify-content: center !important;
    pointer-events: none !important;
    z-index: 4 !important;
    backdrop-filter: blur(8px) !important;
    -webkit-backdrop-filter: blur(8px) !important;
    box-shadow: 0 2px 8px rgba(0, 0, 0, 0.3) !important;
    line-height: 1 !important;
    white-space: nowrap !important;
}

div[data-testid="InputInstructions"] span {
    color: inherit !important;
    font-size: inherit !important;
    font-weight: inherit !important;
}

/* Sidebar-Specific Text Input (Prevent placeholder truncation) */
section[data-testid="stSidebar"] div[data-testid="stTextInput"] div[data-testid="stTextInputRootElement"],
section[data-testid="stSidebar"] div[data-testid="stTextInput"] div[data-baseweb="input"],
section[data-testid="stSidebar"] div[data-testid="stTextInput"] > div > div:has(input),
section[data-testid="stSidebar"] div[data-testid="stTextInput"] div:has(> input) {
    height: 44px !important;
    min-height: 44px !important;
    max-height: 44px !important;
    border-radius: 12px !important;
    padding: 0 12px !important;
}

section[data-testid="stSidebar"] div[data-testid="stTextInput"] input {
    padding: 0 12px 0 32px !important;
    font-size: 0.90rem !important;
    line-height: 44px !important;
    background-size: 16px 16px !important;
    background-position: 8px center !important;
}

section[data-testid="stSidebar"] div[data-testid="InputInstructions"] {
    display: none !important;
}

/* Search Console Header Mast */
.ah-search-mast {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 8px;
    padding: 0 4px;
}

.ah-search-mast-left {
    display: flex;
    align-items: center;
    gap: 8px;
}

.ah-search-mast-title {
    font-size: 0.72rem;
    font-weight: 700;
    color: var(--text-secondary);
    text-transform: uppercase;
    letter-spacing: 0.08em;
}

.ah-search-mast-badge {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.66rem;
    font-weight: 700;
    color: var(--system-teal);
    background: var(--system-teal-dim);
    padding: 2px 7px;
    border-radius: 6px;
    border: 1px solid rgba(100, 210, 255, 0.25);
}

.ah-search-mast-hint {
    font-size: 0.68rem;
    font-weight: 600;
    color: var(--text-tertiary);
    letter-spacing: 0.04em;
}

/* Compact Glass Chip Buttons */
.ah-chip-btn > button {
    background: rgba(255, 255, 255, 0.06) !important;
    color: var(--text-secondary) !important;
    border: 1px solid rgba(255, 255, 255, 0.12) !important;
    border-radius: 999px !important;
    font-size: 0.74rem !important;
    font-weight: 600 !important;
    height: 30px !important;
    min-height: 30px !important;
    max-height: 30px !important;
    padding: 0 12px !important;
    line-height: 28px !important;
    box-shadow: none !important;
    transition: all 0.2s ease !important;
    white-space: nowrap !important;
    display: inline-flex !important;
    align-items: center !important;
    justify-content: center !important;
}

.ah-chip-btn > button:hover {
    background: rgba(10, 132, 255, 0.18) !important;
    border-color: var(--system-blue) !important;
    color: #FFFFFF !important;
    transform: translateY(-1px) !important;
}

.ah-chip-btn > button p {
    font-size: 0.74rem !important;
    font-weight: 600 !important;
    color: inherit !important;
    margin: 0 !important;
    padding: 0 !important;
    line-height: 1 !important;
}

/* Apple Health Telemetry Card */
.ah-telemetry {
    background: var(--bg-card);
    border: 1px solid var(--border-subtle);
    border-radius: 16px;
    padding: 14px 18px;
    margin: 12px 0 16px 0;
    box-shadow: 0 4px 20px rgba(0, 0, 0, 0.25);
}

.ah-telemetry-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 6px;
}

.ah-telemetry-label {
    font-size: 0.68rem;
    font-weight: 700;
    color: var(--text-secondary);
    letter-spacing: 0.08em;
    text-transform: uppercase;
}

.ah-telemetry-status {
    font-size: 0.72rem;
    font-weight: 600;
    color: var(--system-green);
    display: inline-flex;
    align-items: center;
    gap: 6px;
}

.ah-telemetry-title {
    font-size: 1.15rem;
    font-weight: 700;
    color: var(--text-primary);
    letter-spacing: -0.01em;
}

.ah-telemetry-meta {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.78rem;
    color: var(--text-secondary);
    margin-top: 4px;
}

/* ── Apple Health Validation Grid (Tab 2: Ground-Truth Verification) ── */
.ah-val-grid {
    display: grid !important;
    grid-template-columns: 1fr 1fr !important;
    gap: 12px !important;
    width: 100% !important;
    margin: 8px 0 16px 0 !important;
    box-sizing: border-box !important;
}

.ah-val-card {
    background: var(--bg-card) !important;
    border: 1px solid var(--border-subtle) !important;
    border-radius: 16px !important;
    padding: 16px 14px !important;
    text-align: center !important;
    display: flex !important;
    flex-direction: column !important;
    align-items: center !important;
    justify-content: center !important;
    min-height: 82px !important;
    box-sizing: border-box !important;
    box-shadow: 0 2px 10px rgba(0, 0, 0, 0.2) !important;
    transition: transform 0.15s ease, border-color 0.15s ease !important;
}

.ah-val-card:hover {
    border-color: var(--border-highlight) !important;
    transform: translateY(-1px) !important;
}

.ah-val-label {
    font-size: 0.70rem !important;
    font-weight: 700 !important;
    text-transform: uppercase !important;
    letter-spacing: 0.05em !important;
    color: var(--text-secondary) !important;
    margin-bottom: 4px !important;
    line-height: 1.2 !important;
}

.ah-val-value {
    font-size: 1.30rem !important;
    font-weight: 800 !important;
    letter-spacing: -0.01em !important;
    line-height: 1.2 !important;
    margin-bottom: 2px !important;
    display: flex !important;
    align-items: center !important;
    justify-content: center !important;
    gap: 6px !important;
}

.ah-val-sub {
    font-size: 0.70rem !important;
    font-weight: 600 !important;
    line-height: 1.2 !important;
}

/* Apple Metric Tile */
div[data-testid="stMetric"] {
    background: var(--bg-card) !important;
    border: 1px solid var(--border-subtle) !important;
    border-radius: 16px !important;
    padding: 16px 18px 14px !important;
    box-shadow: 0 2px 10px rgba(0, 0, 0, 0.2) !important;
    transition: transform 0.15s ease;
    display: flex !important;
    flex-direction: column !important;
    justify-content: center !important;
    height: 100% !important;
}

div[data-testid="stMetric"]:hover {
    border-color: var(--border-highlight) !important;
}

div[data-testid="stMetric"] label,
div[data-testid="stMetricLabel"] label,
div[data-testid="stMetricLabel"] p {
    font-size: 0.72rem !important;
    font-weight: 700 !important;
    text-transform: uppercase !important;
    letter-spacing: 0.05em !important;
    color: var(--text-secondary) !important;
    margin: 0 !important;
}

div[data-testid="stMetricValue"] {
    font-size: 1.65rem !important;
    font-weight: 800 !important;
    color: var(--text-primary) !important;
    letter-spacing: -0.02em !important;
}

/* iOS Segmented Control Tabs */
button[data-baseweb="tab"] {
    background: transparent !important;
    border-radius: 12px !important;
    color: var(--text-secondary) !important;
    font-weight: 600 !important;
    font-size: 0.95rem !important;
    padding: 10px 22px !important;
    border: none !important;
    transition: all 0.2s ease;
}

button[data-baseweb="tab"][aria-selected="true"] {
    background: var(--bg-card) !important;
    color: var(--text-primary) !important;
    box-shadow: 0 4px 12px rgba(0, 0, 0, 0.4) !important;
}

/* Folium Map Iframe Styling */
iframe[title="streamlit_folium.st_folium"] {
    border-radius: 18px !important;
    border: 1px solid var(--border-subtle) !important;
    box-shadow: 0 4px 20px rgba(0, 0, 0, 0.25) !important;
    display: block !important;
}

/* Outer Scroll Container for Cards */
div[data-testid="stVerticalBlockBorderWrapper"]:has(> div[style*="overflow"]) {
    background: transparent !important;
    border: 1px solid var(--border-subtle) !important;
    border-radius: 18px !important;
    padding: 10px !important;
    box-shadow: none !important;
}
div[data-testid="stVerticalBlockBorderWrapper"]:has(> div[style*="overflow"]):hover {
    transform: none !important;
    background: transparent !important;
}

/* Individual Hospital Activity Cards */
div[data-testid="stVerticalBlockBorderWrapper"]:not(:has(> div[style*="overflow"])) {
    background: var(--bg-card) !important;
    border: 1px solid var(--border-subtle) !important;
    border-radius: 16px !important;
    padding: 14px 16px !important;
    margin-bottom: 10px !important;
    transition: all 0.2s cubic-bezier(0.16, 1, 0.3, 1) !important;
}

div[data-testid="stVerticalBlockBorderWrapper"]:not(:has(> div[style*="overflow"])):hover {
    background: var(--bg-card-hover) !important;
    border-color: var(--border-highlight) !important;
    transform: translateY(-1px);
    box-shadow: 0 6px 20px rgba(0, 0, 0, 0.35) !important;
}



.ah-rank-circle {
    width: 32px;
    height: 32px;
    border-radius: 50%;
    background: var(--bg-card-secondary);
    border: 1px solid var(--border-subtle);
    display: flex;
    align-items: center;
    justify-content: center;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.78rem;
    font-weight: 700;
    color: var(--text-secondary);
    flex-shrink: 0;
}

.ah-hospital-name {
    font-size: 1.05rem;
    font-weight: 700;
    color: var(--text-primary);
    line-height: 1.25;
}

.ah-card-pills {
    display: flex !important;
    flex-wrap: wrap !important;
    gap: 6px !important;
    align-items: center !important;
    margin-bottom: 12px !important;
}

.ah-card-pills p {
    display: inline-flex !important;
    align-items: center !important;
    margin: 0 !important;
    padding: 0 !important;
    gap: 6px !important;
}

.ah-pill {
    display: inline-flex !important;
    align-items: center !important;
    justify-content: center !important;
    gap: 5px !important;
    font-size: 0.72rem !important;
    font-weight: 600 !important;
    padding: 0 10px !important;
    height: 24px !important;
    min-height: 24px !important;
    max-height: 24px !important;
    box-sizing: border-box !important;
    border-radius: 999px !important;
    background: var(--bg-card-secondary) !important;
    color: var(--text-secondary) !important;
    border: 1px solid var(--border-subtle) !important;
    line-height: 22px !important;
    vertical-align: middle !important;
    white-space: nowrap !important;
}

.ah-pill.er {
    background: var(--system-red-dim) !important;
    color: var(--system-red) !important;
    border-color: rgba(255, 69, 58, 0.3) !important;
}

.ah-pill.specialty {
    background: var(--system-orange-dim) !important;
    color: var(--system-orange) !important;
    border-color: rgba(255, 159, 10, 0.25) !important;
}

.ah-pill.beds {
    background: var(--system-teal-dim) !important;
    color: var(--system-teal) !important;
    border-color: rgba(100, 210, 255, 0.25) !important;
}

.ah-distance-group {
    display: flex !important;
    align-items: center !important;
    gap: 6px !important;
    height: 38px !important;
    box-sizing: border-box !important;
}

.ah-distance-val {
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.02rem;
    font-weight: 800;
    color: var(--system-blue);
    line-height: 1;
}

.ah-distance-label {
    font-size: 0.68rem;
    color: var(--text-tertiary);
    font-weight: 500;
    line-height: 1;
}

/* Standby Onboarding Card */
.ah-standby {
    background: var(--bg-card);
    border: 1px solid var(--border-subtle);
    border-radius: 24px;
    padding: 48px 32px;
    text-align: center;
    margin: 24px auto;
    max-width: 680px;
    box-shadow: 0 10px 40px rgba(0, 0, 0, 0.4);
}

.ah-standby-icon {
    width: 64px;
    height: 64px;
    border-radius: 18px;
    background: linear-gradient(135deg, #FF375F 0%, #FF2D55 100%);
    display: flex;
    align-items: center;
    justify-content: center;
    margin: 0 auto 18px auto;
    box-shadow: 0 6px 20px rgba(255, 55, 95, 0.35);
    color: white;
}

/* ── Unified Action Buttons: View on Map & Directions Link in Hospital Cards ── */
/* Elegant Apple Health Red buttons with tactile elevation & luminous glow (no blue color flip on hover) */
div[data-testid="stVerticalBlockBorderWrapper"] div[data-testid="stButton"],
div[data-testid="stVerticalBlockBorderWrapper"] div[data-testid="stLinkButton"] {
    margin: 0 !important;
    padding: 0 !important;
    height: 38px !important;
    min-height: 38px !important;
    display: flex !important;
    align-items: center !important;
}

div[data-testid="stVerticalBlockBorderWrapper"] .stButton > button,
div[data-testid="stVerticalBlockBorderWrapper"] .stFormSubmitButton > button,
div[data-testid="stVerticalBlockBorderWrapper"] .stLinkButton > a,
div[data-testid="stVerticalBlockBorderWrapper"] div[data-testid="stLinkButton"] > a,
div[data-testid="stVerticalBlockBorderWrapper"] button[kind="primary"],
div[data-testid="stVerticalBlockBorderWrapper"] a[data-testid="baseLinkButton-primary"] {
    background: linear-gradient(135deg, #FF453A 0%, #FF375F 100%) !important;
    color: #FFFFFF !important;
    border: 1px solid rgba(255, 255, 255, 0.14) !important;
    border-radius: 12px !important;
    font-weight: 600 !important;
    font-size: 0.82rem !important;
    padding: 8px 14px !important;
    height: 38px !important;
    min-height: 38px !important;
    max-height: 38px !important;
    line-height: 22px !important;
    text-decoration: none !important;
    display: inline-flex !important;
    align-items: center !important;
    justify-content: center !important;
    text-align: center !important;
    box-sizing: border-box !important;
    width: 100% !important;
    box-shadow: 0 2px 8px rgba(255, 55, 95, 0.28) !important;
    transition: transform 0.18s cubic-bezier(0.16, 1, 0.3, 1), box-shadow 0.18s ease, filter 0.18s ease !important;
}

.stButton > button p,
.stLinkButton > a p {
    font-size: 0.82rem !important;
    font-weight: 600 !important;
    color: #FFFFFF !important;
    margin: 0 !important;
    padding: 0 !important;
    line-height: 1 !important;
}

/* Hover: NO COLOR CHANGE TO BLUE! Preserves exact red tone with smooth tactile lift, brightness sheen & matching ambient glow */
div[data-testid="stVerticalBlockBorderWrapper"] .stButton > button:hover,
div[data-testid="stVerticalBlockBorderWrapper"] .stFormSubmitButton > button:hover,
div[data-testid="stVerticalBlockBorderWrapper"] .stLinkButton > a:hover,
div[data-testid="stVerticalBlockBorderWrapper"] div[data-testid="stLinkButton"] > a:hover,
div[data-testid="stVerticalBlockBorderWrapper"] button[kind="primary"]:hover,
div[data-testid="stVerticalBlockBorderWrapper"] a[data-testid="baseLinkButton-primary"]:hover {
    background: linear-gradient(135deg, #FF453A 0%, #FF375F 100%) !important;
    color: #FFFFFF !important;
    border: 1px solid rgba(255, 255, 255, 0.38) !important;
    transform: translateY(-2px) scale(1.02) !important;
    box-shadow: 0 6px 20px rgba(255, 55, 95, 0.50), 0 0 0 1px rgba(255, 255, 255, 0.22) !important;
    filter: brightness(1.10) !important;
    cursor: pointer !important;
}

/* Active / Pressed: Tactile bounce feedback */
div[data-testid="stVerticalBlockBorderWrapper"] .stButton > button:active,
div[data-testid="stVerticalBlockBorderWrapper"] .stLinkButton > a:active,
div[data-testid="stVerticalBlockBorderWrapper"] button[kind="primary"]:active,
div[data-testid="stVerticalBlockBorderWrapper"] a[data-testid="baseLinkButton-primary"]:active {
    transform: translateY(0.5px) scale(0.98) !important;
    box-shadow: 0 2px 6px rgba(255, 55, 95, 0.30) !important;
    filter: brightness(0.95) !important;
}

/* Custom Dark Theme for Leaflet Popups */
.leaflet-popup-content-wrapper {
    background: transparent !important;
    box-shadow: none !important;
    padding: 0 !important;
    border-radius: 14px !important;
}
.leaflet-popup-content {
    margin: 0 !important;
    line-height: normal !important;
}
.leaflet-popup-tip {
    background: #1C1C1E !important;
    box-shadow: 0 4px 12px rgba(0, 0, 0, 0.4) !important;
}
.leaflet-container a.leaflet-popup-close-button {
    color: #8E8E93 !important;
    padding: 8px !important;
}
.leaflet-container a.leaflet-popup-close-button:hover {
    color: #FFFFFF !important;
}

/* ── Mobile Phone Responsive Optimization ── */
@media (max-width: 768px) {
    /* Compact container padding on mobile screens */
    .block-container {
        padding: 1rem 0.75rem 2rem !important;
        max-width: 100% !important;
    }

    /* Masthead: stack brand and status chips cleanly */
    .ah-mast {
        flex-direction: column !important;
        align-items: flex-start !important;
        gap: 12px !important;
        padding: 10px 0 16px 0 !important;
        margin-bottom: 14px !important;
    }

    .ah-brand-group {
        gap: 12px !important;
    }

    .ah-brand-logo {
        height: 40px !important;
    }

    .ah-icon-badge {
        width: 42px !important;
        height: 42px !important;
        border-radius: 12px !important;
    }

    .ah-icon-badge svg {
        width: 22px !important;
        height: 22px !important;
    }

    .ah-title {
        font-size: 1.45rem !important;
        line-height: 1.2 !important;
    }

    .ah-subtitle {
        font-size: 0.76rem !important;
    }

    .ah-stats-chips {
        display: flex !important;
        flex-wrap: wrap !important;
        gap: 6px !important;
        width: 100% !important;
    }

    .ah-stat-chip {
        font-size: 0.70rem !important;
        padding: 4px 10px !important;
    }

    /* Search input iOS zoom prevention (16px text) */
    div[data-testid="stTextInput"] div[data-testid="stTextInputRootElement"],
    div[data-testid="stTextInput"] div[data-baseweb="input"],
    div[data-testid="stTextInput"] > div > div:has(input),
    div[data-testid="stTextInput"] div:has(> input) {
        height: 48px !important;
        min-height: 48px !important;
        border-radius: 14px !important;
        padding: 0 14px !important;
    }
    div[data-testid="stTextInput"] input {
        font-size: 16px !important;
        padding: 0 115px 0 34px !important;
        line-height: 48px !important;
    }
    div[data-testid="InputInstructions"] {
        font-size: 0.66rem !important;
        padding: 3px 8px !important;
        right: 10px !important;
    }

    /* Specialty pills horizontal touch scroll */
    div[data-testid="stPills"] {
        overflow-x: auto !important;
        flex-wrap: nowrap !important;
        -webkit-overflow-scrolling: touch !important;
        padding-bottom: 6px !important;
        scrollbar-width: none;
    }
    div[data-testid="stPills"]::-webkit-scrollbar {
        display: none;
    }
    div[data-testid="stPills"] > div {
        flex-shrink: 0 !important;
    }

    /* ── Metric Layout Systems on Mobile ── */

    /* Universal Metric Tile Alignment on Mobile */
    div[data-testid="stMetric"] {
        padding: 12px 6px !important;
        border-radius: 12px !important;
        display: flex !important;
        flex-direction: column !important;
        align-items: center !important;
        justify-content: center !important;
        text-align: center !important;
        min-height: 76px !important;
        height: 100% !important;
        box-sizing: border-box !important;
    }
    div[data-testid="stMetric"] > div {
        width: 100% !important;
        display: flex !important;
        flex-direction: column !important;
        align-items: center !important;
        justify-content: center !important;
    }
    div[data-testid="stMetricLabel"] {
        min-height: 24px !important;
        display: flex !important;
        align-items: center !important;
        justify-content: center !important;
        text-align: center !important;
        width: 100% !important;
        margin-bottom: 2px !important;
    }
    div[data-testid="stMetricLabel"] label,
    div[data-testid="stMetricLabel"] p {
        font-size: 0.62rem !important;
        font-weight: 700 !important;
        letter-spacing: 0.03em !important;
        text-transform: uppercase !important;
        text-align: center !important;
        width: 100% !important;
        line-height: 1.15 !important;
        word-break: break-word !important;
        margin: 0 !important;
    }
    div[data-testid="stMetricValue"] {
        font-size: 1.22rem !important;
        font-weight: 800 !important;
        letter-spacing: -0.01em !important;
        text-align: center !important;
        width: 100% !important;
        line-height: 1.15 !important;
    }
    div[data-testid="stMetricDelta"] {
        font-size: 0.65rem !important;
        display: flex !important;
        justify-content: center !important;
        text-align: center !important;
        width: 100% !important;
        margin-top: 2px !important;
    }

    /* 3-Column Metric Glance Rows (Tab 1 Summary & Tab 2 Query Benchmarks) */
    div[data-testid="stHorizontalBlock"]:has(> div[data-testid="column"]:nth-child(3):last-child) {
        display: grid !important;
        grid-template-columns: repeat(3, 1fr) !important;
        gap: 6px !important;
        width: 100% !important;
        margin-bottom: 10px !important;
    }
    div[data-testid="stHorizontalBlock"]:has(> div[data-testid="column"]:nth-child(3):last-child) > div[data-testid="column"] {
        width: 100% !important;
        min-width: 0 !important;
        flex: unset !important;
    }

    /* 5-Column Metric Architecture Row (Tab 2: Metric Ball Tree Architecture) */
    div[data-testid="stHorizontalBlock"]:has(> div[data-testid="column"]:nth-child(5)) {
        display: grid !important;
        grid-template-columns: repeat(2, 1fr) !important;
        gap: 8px !important;
        width: 100% !important;
        margin-bottom: 10px !important;
    }
    div[data-testid="stHorizontalBlock"]:has(> div[data-testid="column"]:nth-child(5)) > div[data-testid="column"] {
        width: 100% !important;
        min-width: 0 !important;
        flex: unset !important;
    }
    div[data-testid="stHorizontalBlock"]:has(> div[data-testid="column"]:nth-child(5)) > div[data-testid="column"]:last-child {
        grid-column: span 2 !important;
    }

    /* 2-Column Validation Grid (Tab 2: Ground-Truth Validation) on Mobile */
    .ah-val-grid {
        grid-template-columns: 1fr 1fr !important;
        gap: 8px !important;
        margin: 6px 0 12px 0 !important;
    }
    .ah-val-card {
        padding: 12px 6px !important;
        min-height: 76px !important;
        border-radius: 12px !important;
    }
    .ah-val-label {
        font-size: 0.62rem !important;
        letter-spacing: 0.03em !important;
        margin-bottom: 2px !important;
    }
    .ah-val-value {
        font-size: 1.15rem !important;
        gap: 4px !important;
    }
    .ah-val-sub {
        font-size: 0.62rem !important;
    }

    /* Map height on mobile screens */
    iframe[title="streamlit_folium.st_folium"] {
        height: 360px !important;
        max-height: 48vh !important;
    }

    /* Results scroll container on mobile */
    div[data-testid="stVerticalBlockBorderWrapper"]:has(> div[style*="overflow"]) > div[style*="overflow"] {
        max-height: 480px !important;
        -webkit-overflow-scrolling: touch !important;
    }

    /* Hospital card action row: distance on line 1, buttons side-by-side on line 2 */
    div[data-testid="stVerticalBlockBorderWrapper"] div[data-testid="stHorizontalBlock"]:not(:has(div[data-testid="stMetric"])) {
        display: flex !important;
        flex-direction: row !important;
        flex-wrap: wrap !important;
        align-items: center !important;
        gap: 8px !important;
    }
    div[data-testid="stVerticalBlockBorderWrapper"] div[data-testid="stHorizontalBlock"]:not(:has(div[data-testid="stMetric"])) > div[data-testid="column"]:first-child {
        width: 100% !important;
        flex: 1 1 100% !important;
        margin-bottom: 2px !important;
    }
    div[data-testid="stVerticalBlockBorderWrapper"] div[data-testid="stHorizontalBlock"]:not(:has(div[data-testid="stMetric"])) > div[data-testid="column"]:not(:first-child) {
        width: calc(50% - 4px) !important;
        flex: 1 1 calc(50% - 4px) !important;
        min-width: 0 !important;
    }

    /* Tabs on mobile */
    button[data-baseweb="tab"] {
        padding: 8px 12px !important;
        font-size: 0.82rem !important;
    }

    /* Standby onboarding card on mobile */
    .ah-standby {
        padding: 28px 16px !important;
        border-radius: 18px !important;
        margin: 16px 0 !important;
    }
    .ah-standby h2 {
        font-size: 1.25rem !important;
    }
    .ah-standby p {
        font-size: 0.86rem !important;
    }

    /* Diagnostic table horizontal scroll */
    table {
        display: block !important;
        overflow-x: auto !important;
        white-space: nowrap !important;
    }
}
</style>
""", unsafe_allow_html=True)

# ── Header & Masthead (HospiFind Pulse Waveform Brand) ─────────────────────────

st.markdown(f"""
<div class="ah-mast">
  <div class="ah-brand-group">
    <img src="data:image/png;base64,{LOGO_B64}" class="ah-brand-logo" alt="HospiFind Logo" />
    <div>
      <h1 class="ah-title">HospiFind</h1>
      <div class="ah-subtitle">Spatial Healthcare Radar &nbsp;·&nbsp; Ball Tree Geodesic Engine</div>
    </div>
  </div>
  <div class="ah-stats-chips">
    <div class="ah-stat-chip active"><span class="ah-dot"></span>52,100 Facilities Indexed</div>
    <div class="ah-stat-chip">OpenStreetMap Registry</div>
    <div class="ah-stat-chip">Geodesic Haversine</div>
  </div>
</div>
""", unsafe_allow_html=True)

CSV_FILE = "india_hospitals_real.csv"
DATA_SOURCE = "Real data · © OpenStreetMap contributors (ODbL)"
if not os.path.exists(CSV_FILE):
    st.error(f"Dataset '{CSV_FILE}' not found. Run 'python ingest_real_data.py' to fetch real hospital data.")
    st.stop()

# ── Natural Language Search Bar ───────────────────────────────────────────────

# Handle click from alternative suggestions
if "chosen_suggestion" in st.session_state:
    chosen_place = st.session_state.pop("chosen_suggestion")
    st.session_state["search_query_input"] = chosen_place

if "search_query_input" not in st.session_state:
    st.session_state["search_query_input"] = ""

st.markdown("""
<div class="ah-search-mast">
  <div class="ah-search-mast-left">
    <span class="ah-dot"></span>
    <span class="ah-search-mast-title">Spatial Radar Intelligence</span>
    <span class="ah-search-mast-badge">52,100 Facilities</span>
  </div>
</div>
""", unsafe_allow_html=True)

prompt = st.text_input(
    "Search any place or medical requirement",
    key="search_query_input",
    placeholder="Search town, hospital, or specialty (e.g. Sulthan Bathery, Kozhikode, 3 nearest cardiac in Mumbai)...",
    label_visibility="collapsed"
)
parsed = parse_prompt(prompt) if prompt else {}

# Quick Category Filter Pills (Professional Clean Taxonomy)
quick_categories = [
    "All Facilities",
    "24/7 Emergency",
    "Cardiology",
    "Pediatrics",
    "Orthopedics",
    "Neurology",
    "Ophthalmology & ENT",
    "Oncology"
]
selected_pill = st.pills("Specialty Filter", quick_categories, default="All Facilities", label_visibility="collapsed")

# Map selected category pill to filter criteria
if selected_pill == "24/7 Emergency":
    parsed["emergency"] = True
elif selected_pill == "Cardiology":
    parsed["spec"] = "Cardiac"
elif selected_pill == "Pediatrics":
    parsed["spec"] = "Paediatric"
elif selected_pill == "Orthopedics":
    parsed["spec"] = "Orthopaedic"
elif selected_pill == "Neurology":
    parsed["spec"] = "Neurology"
elif selected_pill == "Ophthalmology & ENT":
    parsed["spec"] = "Eye & ENT"
elif selected_pill == "Oncology":
    parsed["spec"] = "Oncology"

# ── Unresolved Location Alert & Suggestions ────────────────────────────────────
unresolved = parsed.get("unresolved_place")
suggestions = parsed.get("suggestions", [])
if unresolved:
    st.markdown(f"""
    <div style="background: rgba(255, 69, 58, 0.12); border: 1px solid rgba(255, 69, 58, 0.35); border-radius: 16px; padding: 14px 18px; margin: 12px 0 14px 0;">
      <div style="display: flex; align-items: center; gap: 8px; margin-bottom: 5px;">
        <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#FF453A" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round">
          <circle cx="12" cy="12" r="10"></circle>
          <line x1="12" y1="8" x2="12" y2="12"></line>
          <line x1="12" y1="16" x2="12.01" y2="16"></line>
        </svg>
        <span style="color: #FF453A; font-weight: 700; font-size: 0.94rem; letter-spacing: -0.01em;">Location Not Found · Please check place spelling</span>
      </div>
      <div style="color: #EBEBF5; font-size: 0.86rem; line-height: 1.45;">
        Could not locate <b>"{unresolved}"</b> in our hospital registry. Please enter the correct spelling of the place, or add district/state details (e.g. <i>"{unresolved}, Kerala"</i>).
      </div>
    </div>
    """, unsafe_allow_html=True)
    if suggestions:
        st.markdown('<div style="font-size:0.75rem; font-weight:700; color:var(--text-secondary); text-transform:uppercase; letter-spacing:0.05em; margin: 2px 0 8px 2px;">Did you mean one of these alternatives?</div>', unsafe_allow_html=True)
        s_cols = st.columns(len(suggestions))
        for s_idx, s_val in enumerate(suggestions):
            if s_cols[s_idx].button(f"📍 {s_val}", key=f"top_sug_{s_idx}_{s_val}", use_container_width=True):
                st.session_state["chosen_suggestion"] = s_val
                st.rerun()

# ── Sidebar Console Controls ──────────────────────────────────────────────────

with st.sidebar:
    st.markdown(f"""
    <div style="text-align: center; padding: 4px 0 12px 0;">
      <img src="data:image/png;base64,{LOGO_B64}" style="width: 140px; height: auto; display: block; margin: 0 auto; filter: drop-shadow(0 4px 14px rgba(255, 55, 95, 0.45));" alt="HospiFind Logo" />
      <div style="font-weight: 700; font-size: 1.05rem; color: #FFFFFF; margin-top: 8px; letter-spacing: -0.01em;">HospiFind Console</div>
      <div style="font-size: 0.70rem; color: var(--text-secondary); text-transform: uppercase; letter-spacing: 0.08em; font-weight: 600;">Geodesic Spatial Radar</div>
    </div>
    """, unsafe_allow_html=True)
    st.divider()

    st.markdown("### Radar Controls")

    origin_type = st.radio(
        "Origin Mode",
        ["Search Any Place", "District / State", "Current Location", "Custom Coordinates"],
        horizontal=False
    )

    if origin_type == "Search Any Place":
        default_val = parsed.get("city") or ""
        place_input = st.text_input(
            "Enter town, village, or locality:",
            value=default_val,
            placeholder="e.g. Kozhikode, Mumbai, Kakkanad, Connaught Place..."
        )
        if place_input.strip():
            match = resolve_place(place_input.strip())
            if match:
                city, (qlat, qlon) = match
                st.markdown(f"""
                <div class="ah-telemetry">
                  <div class="ah-telemetry-header">
                    <span class="ah-telemetry-label">ORIGIN TARGET</span>
                    <span class="ah-telemetry-status"><span class="ah-dot"></span>LOCKED</span>
                  </div>
                  <div class="ah-telemetry-title">{city}</div>
                  <div class="ah-telemetry-meta">LAT {qlat:.4f}° &nbsp;·&nbsp; LON {qlon:.4f}°</div>
                </div>
                """, unsafe_allow_html=True)
            else:
                side_sugs = get_place_suggestions(place_input.strip(), n=3)
                st.markdown(f"""
                <div class="ah-telemetry" style="border-left: 3px solid var(--system-red);">
                  <div class="ah-telemetry-header">
                    <span class="ah-telemetry-label">ORIGIN TARGET</span>
                    <span class="ah-telemetry-status" style="color: var(--system-red);">SPELLING UNRESOLVED</span>
                  </div>
                  <div class="ah-telemetry-meta" style="color: var(--system-red); font-size: 0.78rem; margin-bottom: 6px;">
                    Could not locate '{place_input}'. Check spelling or select an alternative below:
                  </div>
                </div>
                """, unsafe_allow_html=True)
                if side_sugs:
                    st.caption("Did you mean:")
                    for s_i, s_val in enumerate(side_sugs):
                        if st.button(f"📍 {s_val}", key=f"side_sug_{s_i}_{s_val}", use_container_width=True):
                            st.session_state["chosen_suggestion"] = s_val
                            st.rerun()
                qlat, qlon = None, None
                city = place_input
        else:
            qlat, qlon = None, None
            city = None
    elif origin_type == "Custom Coordinates":
        qlat = st.number_input("Latitude", value=11.0510, format="%.4f")
        qlon = st.number_input("Longitude", value=76.0711, format="%.4f")
        city = "Custom Coordinates"
        st.markdown(f"""
        <div class="ah-telemetry">
          <div class="ah-telemetry-header">
            <span class="ah-telemetry-label">ORIGIN TARGET</span>
            <span class="ah-telemetry-status" style="color: var(--system-blue);">MANUAL</span>
          </div>
          <div class="ah-telemetry-title">Custom Coordinates</div>
          <div class="ah-telemetry-meta">LAT {qlat:.4f}° &nbsp;·&nbsp; LON {qlon:.4f}°</div>
        </div>
        """, unsafe_allow_html=True)
    elif origin_type == "Current Location":
        loc = streamlit_geolocation()
        if loc and loc.get("latitude"):
            qlat, qlon = loc["latitude"], loc["longitude"]
            city = "Current Location"
            st.markdown(f"""
            <div class="ah-telemetry">
              <div class="ah-telemetry-header">
                <span class="ah-telemetry-label">ORIGIN TARGET</span>
                <span class="ah-telemetry-status"><span class="ah-dot"></span>GPS SYNCED</span>
              </div>
              <div class="ah-telemetry-title">Current Location</div>
              <div class="ah-telemetry-meta">LAT {qlat:.4f}° &nbsp;·&nbsp; LON {qlon:.4f}°</div>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="ah-telemetry" style="border-left: 3px solid var(--system-orange);">
              <div class="ah-telemetry-header">
                <span class="ah-telemetry-label">ORIGIN TARGET</span>
                <span class="ah-telemetry-status" style="color: var(--system-orange);">AWAITING GPS</span>
              </div>
              <div class="ah-telemetry-meta" style="color: var(--text-secondary);">Click geolocation detection above, or switch to Search Any Place.</div>
            </div>
            """, unsafe_allow_html=True)
            st.stop()
    else:
        # Hierarchical State & District Dropdown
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
        state = st.selectbox(
            "State / Region",
            state_names, 
            index=state_names.index(default_state) if default_state in state_names else 0
        )
        
        districts_in_state = DISTRICTS_BY_STATE[state]
        dist_names = list(districts_in_state.keys())
        dist_idx = dist_names.index(default_district) if default_district in dist_names else 0
        district = st.selectbox("District / City", dist_names, index=dist_idx)
        
        qlat, qlon = districts_in_state[district]
        city = district
        st.markdown(f"""
        <div class="ah-telemetry">
          <div class="ah-telemetry-header">
            <span class="ah-telemetry-label">ORIGIN TARGET</span>
            <span class="ah-telemetry-status"><span class="ah-dot"></span>LOCKED</span>
          </div>
          <div class="ah-telemetry-title">{district}, {state}</div>
          <div class="ah-telemetry-meta">LAT {qlat:.4f}° &nbsp;·&nbsp; LON {qlon:.4f}°</div>
        </div>
        """, unsafe_allow_html=True)

    mode = st.radio(
        "Search Algorithm",
        ["Range search", "Nearest (NN)", "k-Nearest (k-NN)"],
        index={"range": 0, "nn": 1, "knn": 2}.get(parsed.get("mode"), 0)
    )

    radius, k_val = parsed.get("radius") or 10.0, parsed.get("k") or 5
    if mode == "Range search":
        radius = st.number_input("Search Radius (km)", 1.0, 500.0, float(radius), 1.0)
    elif mode == "k-Nearest (k-NN)":
        k_val = st.slider("Target Facility Count (k)", 1, 30, int(k_val))

    st.divider()
    st.markdown("### Medical Filters")
    er_only = st.toggle("24/7 Emergency Department Only", value=parsed.get("emergency", False))
    min_beds = st.number_input("Minimum Bed Capacity", 0, 3000, 0, 5)
    
    specs = ["All", "General", "Multi-speciality", "Cardiac", "Neurology", "Orthopaedic", "Paediatric",
             "Oncology", "Maternity", "Eye & ENT", "Trauma & Emergency", "Dermatology", "Urology",
             "Gastroenterology", "Pulmonology", "Nephrology"]
    selected_spec_idx = specs.index(parsed["spec"]) if parsed.get("spec") in specs else 0
    spec = st.selectbox("Speciality", specs, index=selected_spec_idx)

    with st.expander("Advanced Tree Configuration"):
        leaf_size = st.slider("Tree Leaf Size", 10, 50, 20)
        map_limit = st.slider("Max Map Facility Markers", 200, 3000, 1000, 200)

# Override origin if parsed from search prompt and not using GPS/Custom
if parsed.get("qlat") and origin_type not in ("Current Location", "Custom Coordinates"):
    qlat, qlon = parsed["qlat"], parsed["qlon"]
    city = parsed.get("city", city)

# ── Load Database & Index ─────────────────────────────────────────────────────

with st.spinner(f"Loading {CSV_FILE} and calibrating Ball Tree..."):
    tree, all_hospitals, build_s = load_and_build(CSV_FILE, leaf_size)
TOTAL = len(all_hospitals)

# ── Standby State (HospiFind Brand Graphic) ───────────────────────────────────

if qlat is None or qlon is None:
    if parsed.get("unresolved_place"):
        unres = parsed["unresolved_place"]
        sugs = parsed.get("suggestions", [])
        st.markdown(f"""
        <div class="ah-standby" style="border: 1px solid rgba(255, 69, 58, 0.4); box-shadow: 0 8px 32px rgba(255, 69, 58, 0.15);">
          <div style="width: 58px; height: 58px; border-radius: 18px; background: rgba(255, 69, 58, 0.15); border: 1px solid rgba(255, 69, 58, 0.35); display: flex; align-items: center; justify-content: center; margin: 0 auto 16px auto; color: var(--system-red);">
            <svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.3" stroke-linecap="round" stroke-linejoin="round">
              <circle cx="12" cy="12" r="10"></circle>
              <line x1="12" y1="8" x2="12" y2="12"></line>
              <line x1="12" y1="16" x2="12.01" y2="16"></line>
            </svg>
          </div>
          <h2 style="margin: 0 0 8px 0; font-size: 1.55rem; letter-spacing: -0.02em; color: #FFFFFF;">Location Not Found: "{unres}"</h2>
          <p style="color: var(--text-secondary); font-size: 0.95rem; line-height: 1.5; margin-bottom: 20px;">
            Please enter the correct spelling of the place, or select one of the suggested destinations below to scan matching healthcare facilities:
          </p>
        </div>
        """, unsafe_allow_html=True)
        if sugs:
            st.markdown('<div style="text-align:center; font-size:0.75rem; font-weight:700; color:var(--text-secondary); text-transform:uppercase; letter-spacing:0.06em; margin: 6px 0 10px 0;">Did you mean one of these alternatives?</div>', unsafe_allow_html=True)
            s_cols = st.columns(len(sugs))
            for s_i, s_name in enumerate(sugs):
                if s_cols[s_i].button(f"📍 {s_name}", key=f"standby_sug_{s_i}_{s_name}", use_container_width=True):
                    st.session_state["chosen_suggestion"] = s_name
                    st.rerun()
    else:
        st.markdown(f"""
        <div class="ah-standby">
          <img src="data:image/png;base64,{LOGO_B64}" style="width: 200px; height: auto; margin: 0 auto 20px auto; display: block; filter: drop-shadow(0 8px 24px rgba(255, 55, 95, 0.5));" alt="HospiFind Logo" />
          <h2 style="margin: 0 0 10px 0; font-size: 1.6rem; letter-spacing: -0.02em;">Ready to Search Healthcare Facilities</h2>
          <p style="color: var(--text-secondary); font-size: 0.95rem; line-height: 1.5; margin-bottom: 24px;">
            Enter any town, locality, or landmark in the search field above, or select your location in the sidebar to scan <b>52,100 verified hospitals</b> across India with sub-millisecond geodesic precision.
          </p>
          <div style="display: flex; gap: 8px; flex-wrap: wrap; justify-content: center;">
            <span class="ah-pill">Hospitals in Kozhikode</span>
            <span class="ah-pill">Emergency hospitals near Aluva</span>
            <span class="ah-pill">3 nearest cardiac hospitals in Mumbai</span>
            <span class="ah-pill">Pantheerankavu, Kerala</span>
          </div>
        </div>
        """, unsafe_allow_html=True)
    st.stop()

# ── Reset Focus if Origin Changes ─────────────────────────────────────────────

if "last_query_coords" not in st.session_state:
    st.session_state["last_query_coords"] = (qlat, qlon)
elif st.session_state["last_query_coords"] != (qlat, qlon):
    st.session_state["last_query_coords"] = (qlat, qlon)
    if "focused_hospital" in st.session_state:
        del st.session_state["focused_hospital"]
    st.session_state["map_view"] = (qlat, qlon, 12)
    st.session_state["fly_id"] = st.session_state.get("fly_id", 0) + 1

# ── Core Search Execution ─────────────────────────────────────────────────────

RUNS = 5
mode_key = {"Range search": "range", "Nearest (NN)": "nn", "k-Nearest (k-NN)": "knn"}[mode]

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
    search_label = f"Within {radius:.0f} km"
elif mode_key == "nn":
    t0 = time.perf_counter()
    for _ in range(RUNS): pt, d = tree.nearest(qlat, qlon, keep)
    bt_us = (time.perf_counter() - t0) / RUNS * 1e6
    results = [(d, pt)] if pt is not None else []
    t0 = time.perf_counter(); bf_results = tree.brute_force_knn(qlat, qlon, 1, keep); bf_us = (time.perf_counter()-t0)*1e6
    search_label = "Nearest Facility (NN)"
else:
    t0 = time.perf_counter()
    for _ in range(RUNS): results = tree.knn(qlat, qlon, k_val, keep)
    bt_us = (time.perf_counter() - t0) / RUNS * 1e6
    t0 = time.perf_counter(); bf_results = tree.brute_force_knn(qlat, qlon, k_val, keep); bf_us = (time.perf_counter()-t0)*1e6
    search_label = f"Top {k_val} Nearest Facilities (k-NN)"

speedup = bf_us / bt_us if bt_us > 0 else 1.0

# Validation against exhaustive scan (exact coordinates match)
raw_bt_ids = {(round(h["lat"], 5), round(h["lon"], 5)) for _, h in results}
raw_bf_ids = {(round(h["lat"], 5), round(h["lon"], 5)) for _, h in bf_results}
matches = raw_bt_ids == raw_bf_ids
match_pct = len(raw_bt_ids & raw_bf_ids) / len(raw_bf_ids) * 100 if raw_bf_ids else 100.0
found_names = {h["name"] for _, h in results}
meta = tree.meta_info(TOTAL)

def place(h):
    return ", ".join(p for p in (h["city"].strip(), h["state"].strip()) if p)

# ── Clean Native Tabs ─────────────────────────────────────────────────────────

tab_radar, tab_engine = st.tabs(["Facility Radar & Map", "Engine Diagnostics"])

# ── TAB 1: RADAR & MAP ────────────────────────────────────────────────────────

focused = st.session_state.get("focused_hospital")

with tab_radar:
    # ── Top Summary Header Row (Aligned across full width) ──
    if focused:
        f_col_info, f_col_btn = st.columns([3.2, 0.8])
        f_col_info.markdown(f"""
        <div style="background:var(--system-blue-dim); border:1px solid rgba(10,132,255,0.35); border-radius:12px; padding:7px 12px; font-size:0.82rem; color:var(--system-blue); font-weight:700;">
          📍 Target #{focused['rank']:02d}: {focused['name']} ({focused['dist']:.2f} km)
        </div>
        """, unsafe_allow_html=True)
        if f_col_btn.button("Reset View", key="reset_focus", use_container_width=True):
            del st.session_state["focused_hospital"]
            st.session_state["fly_id"] = st.session_state.get("fly_id", 0) + 1
            st.rerun()
    else:
        st.markdown(f"### Healthcare Radar · {search_label}")
        st.caption(f"Origin: **{city}** ({qlat:.4f}, {qlon:.4f}) · Straight-line geodesic distance (Haversine)")

    h_c1, h_c2, h_c3 = st.columns(3)
    h_c1.metric("Matching", f"{len(results):,}")
    h_c2.metric("Total DB", f"{TOTAL:,}")
    h_c3.metric("Engine Time", f"{bt_us:.0f} µs")

    st.write("")

    # ── Aligned Split View (Map & Hospital List Start at the Exact Same Line) ──
    MAP_HEIGHT = 620
    col_map, col_results = st.columns([1.4, 1.2], gap="large")

    with col_map:
        if focused:
            target_lat, target_lon = focused["lat"], focused["lon"]
            target_zoom = 16
        else:
            target_lat, target_lon = qlat, qlon
            target_zoom = 12

        # Directly initialize Leaflet at target coordinates for instantaneous and reliable rendering
        m = folium.Map(location=[target_lat, target_lon], zoom_start=target_zoom, tiles="OpenStreetMap")
        
        if mode_key == "range":
            folium.Circle(
                [qlat, qlon],
                radius=radius * 1000,
                color="#0A84FF",
                fill=True,
                fill_opacity=0.06,
                weight=2,
                dash_array="6"
            ).add_to(m)

        # Primary Result Markers (Figma-Designed Vector System)
        found_cl = MarkerCluster(name="Matching Hospitals").add_to(m)
        for d, h in results[:map_limit]:
            is_focused = focused and (h["name"] == focused["name"])
            h_name_clean = safe_map_text(h["name"])
            h_name_html = safe_map_html(h["name"])
            h_spec_html = safe_map_html(h["spec"])
            h_place_html = safe_map_html(place(h))
            popup_html = f"""
            <div style="font-family: -apple-system, BlinkMacSystemFont, 'SF Pro Text', 'Inter', sans-serif; font-size: 13px; min-width: 220px; background: #1C1C1E; color: #FFFFFF; padding: 14px 16px; border-radius: 14px; box-shadow: 0 8px 28px rgba(0,0,0,0.55); border: 1px solid rgba(255,255,255,0.08);">
              <div style="font-size: 14px; font-weight: 700; color: #FFFFFF; line-height: 1.25; margin-bottom: 6px;">{h_name_html}</div>
              <div style="display: flex; gap: 4px; flex-wrap: wrap; margin-bottom: 8px;">
                <span style="background: rgba(255, 159, 10, 0.18); color: #FF9F0A; font-size: 10px; font-weight: 600; padding: 2px 7px; border-radius: 999px; border: 1px solid rgba(255, 159, 10, 0.3);">{h_spec_html}</span>
                {'<span style="background: rgba(255, 69, 58, 0.18); color: #FF453A; font-size: 10px; font-weight: 600; padding: 2px 7px; border-radius: 999px; border: 1px solid rgba(255, 69, 58, 0.3);">24/7 ER</span>' if h['emergency'] else ''}
                {f'<span style="background: rgba(100, 210, 255, 0.18); color: #64D2FF; font-size: 10px; font-weight: 600; padding: 2px 7px; border-radius: 999px; border: 1px solid rgba(100, 210, 255, 0.3);">{h["beds"]} beds</span>' if h['beds'] else ''}
              </div>
              {f'<div style="color: #8E8E93; font-size: 11px; margin-bottom: 6px;">{h_place_html}</div>' if h_place_html else ''}
              <div style="font-family: \'JetBrains Mono\', monospace; font-size: 12px; font-weight: 700; color: #0A84FF; margin-bottom: 12px;">{d:.2f} km <span style="font-size: 10px; font-weight: 500; color: #636366;">(Haversine)</span></div>
              <a href="https://www.google.com/maps/dir/?api=1&origin={qlat},{qlon}&destination={h['lat']},{h['lon']}" target="_blank" style="background: #0A84FF; color: #FFFFFF; padding: 7px 12px; border-radius: 9px; text-decoration: none; font-weight: 600; font-size: 11px; display: block; text-align: center; box-shadow: 0 2px 8px rgba(10, 132, 255, 0.4);">Directions ↗</a>
            </div>
            """
            if is_focused:
                focused_icon_html = """
                <div style="width: 42px; height: 42px; display: flex; align-items: center; justify-content: center; position: relative;">
                  <div style="position: absolute; width: 42px; height: 42px; border-radius: 50%; background: rgba(255, 55, 95, 0.35); animation: ah-pulse 1.8s infinite ease-in-out;"></div>
                  <div style="position: relative; width: 30px; height: 30px; border-radius: 10px; background: linear-gradient(135deg, #FF375F 0%, #FF2D55 100%); border: 2px solid #FFFFFF; box-shadow: 0 4px 16px rgba(255, 45, 85, 0.55); display: flex; align-items: center; justify-content: center;">
                    <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#FFFFFF" stroke-width="3" stroke-linecap="round" stroke-linejoin="round">
                      <line x1="12" y1="5" x2="12" y2="19"></line>
                      <line x1="5" y1="12" x2="19" y2="12"></line>
                    </svg>
                  </div>
                </div>
                """
                folium.Marker(
                    [h["lat"], h["lon"]],
                    tooltip=f"Selected: {h_name_clean}",
                    popup=folium.Popup(popup_html, max_width=270, show=True),
                    icon=folium.DivIcon(html=focused_icon_html, icon_size=(42, 42), icon_anchor=(21, 21))
                ).add_to(m)
                folium.Circle(
                    [h["lat"], h["lon"]],
                    radius=160,
                    color="#FF375F",
                    fill=True,
                    fill_opacity=0.18,
                    weight=1.5
                ).add_to(m)
            else:
                matching_icon_html = """
                <div style="width: 26px; height: 26px; display: flex; align-items: center; justify-content: center; position: relative; cursor: pointer;">
                  <div style="position: absolute; width: 26px; height: 26px; border-radius: 50%; background: rgba(255, 159, 10, 0.22);"></div>
                  <div style="position: relative; width: 20px; height: 20px; border-radius: 6px; background: #FF9F0A; border: 1.5px solid #FFFFFF; box-shadow: 0 2px 8px rgba(0,0,0,0.4); display: flex; align-items: center; justify-content: center; font-family: -apple-system, sans-serif; font-weight: 800; font-size: 10px; color: #FFFFFF;">
                    H
                  </div>
                </div>
                """
                folium.Marker(
                    [h["lat"], h["lon"]],
                    tooltip=h_name_clean,
                    popup=folium.Popup(popup_html, max_width=270),
                    icon=folium.DivIcon(html=matching_icon_html, icon_size=(26, 26), icon_anchor=(13, 13))
                ).add_to(found_cl)

        # Background nearby facilities (Figma Cyan Orbital Dots)
        other_cl = MarkerCluster(name="Other Nearby Facilities").add_to(m)
        for d, h in tree.range_search(qlat, qlon, radius if mode_key == "range" else 20)[:map_limit]:
            if h["name"] not in found_names:
                nearby_name_clean = safe_map_text(h["name"])
                nearby_name_html = safe_map_html(h["name"])
                nearby_spec_html = safe_map_html(h["spec"])
                nearby_popup = f"""
                <div style="font-family: -apple-system, sans-serif; font-size: 12px; min-width: 170px; background: #1C1C1E; color: #FFFFFF; padding: 10px 12px; border-radius: 10px; box-shadow: 0 4px 16px rgba(0,0,0,0.5); border: 1px solid rgba(255,255,255,0.08);">
                  <b style="color: #FFFFFF;">{nearby_name_html}</b><br>
                  <span style="color: #64D2FF; font-size: 11px;">{nearby_spec_html}</span><br>
                  <span style="font-family: \'JetBrains Mono\', monospace; color: #0A84FF; font-weight: 700; font-size: 11px;">{d:.2f} km</span>
                </div>
                """
                nearby_icon_html = """
                <div style="width: 14px; height: 14px; display: flex; align-items: center; justify-content: center;">
                  <div style="width: 8px; height: 8px; border-radius: 50%; background: #64D2FF; border: 1.5px solid #FFFFFF; box-shadow: 0 0 6px rgba(100, 210, 255, 0.6);"></div>
                </div>
                """
                folium.Marker(
                    [h["lat"], h["lon"]],
                    tooltip=nearby_name_clean,
                    popup=folium.Popup(nearby_popup, max_width=220),
                    icon=folium.DivIcon(html=nearby_icon_html, icon_size=(14, 14), icon_anchor=(7, 7))
                ).add_to(other_cl)

        # Origin Marker (Figma Apple Maps GPS Radar Beacon)
        origin_city_html = safe_map_html(city)
        origin_icon_html = """
        <div style="width: 38px; height: 38px; display: flex; align-items: center; justify-content: center; position: relative;">
          <div style="position: absolute; width: 38px; height: 38px; border-radius: 50%; background: rgba(10, 132, 255, 0.22); animation: ah-pulse 2.2s infinite ease-in-out;"></div>
          <div style="position: absolute; width: 26px; height: 26px; border-radius: 50%; background: rgba(10, 132, 255, 0.35); border: 1.5px solid #0A84FF;"></div>
          <div style="position: relative; width: 14px; height: 14px; border-radius: 50%; background: #FFFFFF; box-shadow: 0 0 10px #0A84FF; display: flex; align-items: center; justify-content: center;">
            <div style="width: 6px; height: 6px; border-radius: 50%; background: #0A84FF;"></div>
          </div>
        </div>
        """
        origin_popup = f"""
        <div style="font-family: -apple-system, sans-serif; font-size: 12px; background: #1C1C1E; color: #FFFFFF; padding: 10px 14px; border-radius: 12px; box-shadow: 0 4px 16px rgba(0,0,0,0.5); border: 1px solid rgba(255,255,255,0.08);">
          <div style="color: #0A84FF; font-weight: 700; font-size: 11px; text-transform: uppercase; letter-spacing: 0.05em; margin-bottom: 2px;">Search Origin Target</div>
          <b style="font-size: 13px; color: #FFFFFF;">{origin_city_html}</b><br>
          <span style="font-family: \'JetBrains Mono\', monospace; color: #8E8E93; font-size: 10px;">LAT {qlat:.4f}° · LON {qlon:.4f}°</span>
        </div>
        """
        folium.Marker(
            [qlat, qlon],
            popup=folium.Popup(origin_popup, max_width=240),
            tooltip="Search Origin",
            icon=folium.DivIcon(html=origin_icon_html, icon_size=(38, 38), icon_anchor=(19, 19))
        ).add_to(m)
        folium.LayerControl().add_to(m)

        map_key = f"folium_radar_{round(target_lat, 4)}_{round(target_lon, 4)}_{target_zoom}"
        map_data = st_folium(m, width="100%", height=MAP_HEIGHT, key=map_key, returned_objects=["last_clicked"])
        if map_data and map_data.get("last_clicked"):
            c = map_data["last_clicked"]
            st.info(f"Map pin clicked: ({c['lat']:.4f}, {c['lng']:.4f})")

    with col_results:
        if not results:
            st.markdown(f"""
            <div class="ah-card" style="text-align: center; padding: 36px 20px; height: {MAP_HEIGHT}px; display: flex; flex-direction: column; justify-content: center; align-items: center; border: 1px solid var(--border-subtle); border-radius: 18px;">
              <img src="data:image/png;base64,{LOGO_B64}" style="width: 130px; height: auto; opacity: 0.75; margin-bottom: 14px; filter: drop-shadow(0 4px 14px rgba(255, 55, 95, 0.35));" alt="HospiFind" />
              <b style="color: var(--text-primary); font-size: 1.15rem; margin-bottom: 6px;">No Facilities Matching Criteria</b>
              <div style="color: var(--text-secondary); font-size: 0.88rem; margin-bottom: 16px; max-width: 320px; line-height: 1.45;">
                No hospitals matched within <b>{radius:.0f} km</b> of <b>{city}</b> with the current filters.
              </div>
              <div style="background: rgba(255,255,255,0.04); border: 1px solid var(--border-subtle); border-radius: 12px; padding: 12px 16px; max-width: 320px; text-align: left; font-size: 0.82rem; color: #8E8E93; line-height: 1.5; margin-bottom: 14px;">
                <b style="color: #FFFFFF;">Suggested Alternatives:</b><br>
                • Expand search radius in the sidebar (e.g. 25–50 km)<br>
                • Switch Speciality to <b>All</b> or <b>Multi-speciality</b><br>
                • Disable <i>24/7 Emergency Only</i> filter
              </div>
            </div>
            """, unsafe_allow_html=True)
            e_col1, e_col2 = st.columns(2)
            if e_col1.button("🔍 Expand to 35 km", key="btn_expand_radius", use_container_width=True):
                st.session_state["chosen_suggestion"] = f"{city} 35 km"
                st.rerun()
            if e_col2.button("🏥 5 Nearest Hospitals", key="btn_nearest_fallback", use_container_width=True):
                st.session_state["chosen_suggestion"] = f"5 nearest hospitals in {city}"
                st.rerun()
        else:
            with st.container(height=MAP_HEIGHT):
                spec_icons = {
                    "General": '<svg width="10" height="10" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round" style="margin-right:3px;"><path d="M12 6v12M6 12h12"/></svg>',
                    "Multi-speciality": '<svg width="10" height="10" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round" style="margin-right:3px;"><path d="M12 6v12M6 12h12"/></svg>',
                    "Cardiac": '<svg width="10" height="10" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round" style="margin-right:3px;"><path d="M19 14c1.49-1.46 3-3.21 3-5.5A5.5 5.5 0 0 0 16.5 3c-1.76 0-3 .5-4.5 2-1.5-1.5-2.74-2-4.5-2A5.5 5.5 0 0 0 2 8.5c0 2.3 1.5 4.05 3 5.5l7 7Z"/></svg>',
                    "Neurology": '<svg width="10" height="10" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round" style="margin-right:3px;"><path d="M12 2a5 5 0 0 1 5 5v1a4 4 0 0 1 3 3.9V13a5 5 0 0 1-5 5h-1a2 2 0 0 1-2 2H12a2 2 0 0 1-2-2h-1a5 5 0 0 1-5-5v-1.1A4 4 0 0 1 7 8V7a5 5 0 0 1 5-5z"/></svg>',
                    "Orthopaedic": '<svg width="10" height="10" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round" style="margin-right:3px;"><path d="M18 10h-1.26A8 8 0 1 0 9 20h9a3 3 0 0 0 0-6h-1"/></svg>',
                    "Paediatric": '<svg width="10" height="10" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round" style="margin-right:3px;"><path d="M12 21a9 9 0 1 0 0-18 9 9 0 0 0 0 18z"/><circle cx="9" cy="10" r="1"/><circle cx="15" cy="10" r="1"/><path d="M9.5 15a3.5 3.5 0 0 0 5 0"/></svg>',
                    "Oncology": '<svg width="10" height="10" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round" style="margin-right:3px;"><path d="M12 2v20M17 5H9.5a3.5 3.5 0 0 0 0 7h5a3.5 3.5 0 0 1 0 7H6"/></svg>',
                    "Eye & ENT": '<svg width="10" height="10" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round" style="margin-right:3px;"><path d="M2 12s3-7 10-7 10 7 10 7-3 7-10 7-10-7-10-7Z"/><circle cx="12" cy="12" r="3"/></svg>',
                    "Trauma & Emergency": '<svg width="10" height="10" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round" style="margin-right:3px;"><polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2"/></svg>',
                }
                for rank, (dist, h) in enumerate(results[:50], 1):
                    with st.container(border=True):
                        s_icon = spec_icons.get(h["spec"], "")
                        pills = [f'<span class="ah-pill specialty">{s_icon}{h["spec"]}</span>']
                        if h["emergency"]:
                            pills.append('<span class="ah-pill er"><svg width="10" height="10" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round" style="margin-right:3px;"><circle cx="12" cy="12" r="10"></circle><line x1="12" y1="8" x2="12" y2="12"></line><line x1="12" y1="16" x2="12.01" y2="16"></line></svg>24/7 Emergency</span>')
                        if h["beds"]:
                            pills.append(f'<span class="ah-pill beds"><svg width="10" height="10" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round" style="margin-right:3px;"><path d="M2 4v16M2 8h18a2 2 0 0 1 2 2v10M2 17h20M6 8v9"/></svg>{h["beds"]} beds</span>')
                        loc_str = place(h)
                        if loc_str:
                            pills.append(f'<span class="ah-pill"><svg width="10" height="10" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round" style="margin-right:3px;"><path d="M20 10c0 6-8 12-8 12s-8-6-8-12a8 8 0 0 1 16 0Z"/><circle cx="12" cy="10" r="3"/></svg>{loc_str}</span>')
                        all_pills_html = "".join(pills)

                        directions_url = f"https://www.google.com/maps/dir/?api=1&origin={qlat},{qlon}&destination={h['lat']},{h['lon']}"
                        card_h_name = safe_map_html(h["name"])

                        st.markdown(f'<div style="display:flex; align-items:flex-start; gap:12px; margin-bottom:8px;"><div class="ah-rank-circle">{rank:02d}</div><div><div class="ah-hospital-name">{card_h_name}</div></div></div><div class="ah-card-pills">{all_pills_html}</div>', unsafe_allow_html=True)

                        c_dist, c_view, c_dir = st.columns([1.4, 1.3, 1.3], gap="small")
                        c_dist.markdown(f"""
                        <div class="ah-distance-group">
                          <span class="ah-distance-val">{dist:.2f} km</span>
                          <span class="ah-distance-label">(Haversine)</span>
                        </div>
                        """, unsafe_allow_html=True)

                        if c_view.button("View on Map", key=f"focus_{rank}_{h['lat']}_{h['lon']}", use_container_width=True, type="primary"):
                            st.session_state["focused_hospital"] = {
                                "name": h["name"], "lat": h["lat"], "lon": h["lon"],
                                "rank": rank, "dist": dist, "spec": h["spec"],
                                "beds": h["beds"], "emergency": h["emergency"], "place": place(h)
                            }
                            st.session_state["fly_id"] = st.session_state.get("fly_id", 0) + 1
                            st.rerun()

                        c_dir.link_button("Directions ↗", directions_url, use_container_width=True, type="primary")

# ── TAB 2: ENGINE DIAGNOSTICS ─────────────────────────────────────────────────

with tab_engine:
    st.markdown("### Spatial Query Benchmarks")
    st.caption(f"Real-time benchmark comparing custom Ball Tree traversal against an exhaustive brute-force baseline ({TOTAL:,} points).")
    
    p1, p2, p3 = st.columns(3)
    p1.metric("Ball Tree Query Time", f"{bt_us:.0f} µs", help=f"Averaged over {RUNS} consecutive runs")
    p2.metric("Brute Force Scan Time", f"{bf_us:.0f} µs")
    p3.metric("Acceleration Factor", f"{speedup:.1f}×", delta="Ball Tree Faster" if speedup >= 1 else "Direct Scan Faster")

    st.write("")
    st.markdown("### Ground-Truth Accuracy Validation")
    st.caption("Verifying 100% mathematical precision: Every candidate produced by the Ball Tree is checked against an unpruned linear scan.")
    
    if matches:
        val_status_html = """
        <span style="color: var(--system-green); display: inline-flex; align-items: center; gap: 5px;">
          <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round">
            <polyline points="20 6 9 17 4 12"></polyline>
          </svg>
          PASS · 100%
        </span>
        """
        val_sub = '<span style="color: var(--system-green);">Exact Precision Match</span>'
        overlap_sub = '<span style="color: var(--system-green);">Zero Discrepancies</span>'
    else:
        val_status_html = """
        <span style="color: var(--system-red); display: inline-flex; align-items: center; gap: 5px;">
          <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round">
            <circle cx="12" cy="12" r="10"></circle>
            <line x1="15" y1="9" x2="9" y2="15"></line>
            <line x1="9" y1="9" x2="15" y2="15"></line>
          </svg>
          FAIL
        </span>
        """
        val_sub = '<span style="color: var(--system-red);">Discrepancy Detected</span>'
        overlap_sub = '<span style="color: var(--system-red);">Precision Variance</span>'

    st.markdown(f"""
    <div class="ah-val-grid">
      <div class="ah-val-card">
        <div class="ah-val-label">Validation Outcome</div>
        <div class="ah-val-value">{val_status_html}</div>
        <div class="ah-val-sub">{val_sub}</div>
      </div>
      <div class="ah-val-card">
        <div class="ah-val-label">Overlap with Ground Truth</div>
        <div class="ah-val-value" style="color: #FFFFFF;">{match_pct:.1f}%</div>
        <div class="ah-val-sub">{overlap_sub}</div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    st.write("")
    st.markdown("### Metric Ball Tree Architecture")
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Total Nodes", f"{meta['total_nodes']:,}")
    m2.metric("Leaf Nodes", f"{meta['leaf_nodes']:,}")
    m3.metric("Tree Depth", meta["height"])
    m4.metric("Avg Pts / Leaf", meta["avg_points_per_leaf"])
    m5.metric("Theoretical Height", meta["theoretical_height"], help="log₂(Total / leaf_size)")

    st.write("")
    with st.expander("Comparative System Architecture: Ball Tree vs Commercial Recommendation Engines"):
        st.markdown("""
| Dimension | HospiFind Ball Tree Architecture | Commercial Platforms (Google Maps / Practo) |
|---|---|---|
| **Distance Metric** | Great-circle Geodesic (Haversine formula, Earth R = 6,371 km) | Road-network routing distance & live traffic time estimates |
| **Spatial Indexing** | Metric Ball Tree with Triangle Inequality pruning | Geohashes, Quadtrees, or R-trees layered with highway graph indexes |
| **Ranking Pipeline** | Deterministic pure proximity & strict medical filters | Multimodal ranking (sponsored ads, popularity, distance, review score) |
| **Data Integrity** | Static curated OpenStreetMap facility registry | Real-time crowdsourced & hospital partner feeds |

*Note: Straight-line geodesic distance and driving-network routing distance naturally differ due to terrain contours and road topologies.*
        """)
