"""
Ingest REAL hospital data for India from OpenStreetMap (Overpass API)
=====================================================================
Fetches and cleans real, mapped hospitals across India from OpenStreetMap.

Output: india_hospitals_real.csv with the exact schema the app expects:
    name, latitude, longitude, speciality, beds, emergency, city, state, source

Data: © OpenStreetMap contributors, licensed ODbL 1.0
      (https://www.openstreetmap.org/copyright)

Run:  python ingest_real_data.py
Deps: none beyond the standard library (uses urllib, not requests).
"""

import csv
import http.client
import json
import math
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

# Multiple mirrors in case one is rate-limited or down.
OVERPASS_MIRRORS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
]

OUTPUT_CSV = "india_hospitals_real.csv"

# Query both tags: some mappers use amenity=hospital, others healthcare=hospital.
# `out center` gives ways/relations a coordinate too.
OVERPASS_QUERY = """[out:json][timeout:180];
area["ISO3166-1"="IN"][admin_level=2]->.in;
(
  nwr["amenity"="hospital"](area.in);
  nwr["healthcare"="hospital"](area.in);
);
out center;"""

# OSM healthcare:speciality / specialty -> the app's 16 categories
# (exact spellings/casing the app filters on). Checked in order; first
# match wins. Unmapped rows become "General".
SPECIALITY_RULES = [
    ("Cardiac",             ["cardi", "heart"]),
    ("Neurology",           ["neuro", "brain"]),
    ("Orthopaedic",         ["ortho", "bone", "traumat"]),
    ("Paediatric",          ["pediatr", "paediatr", "child"]),
    ("Oncology",            ["onco", "cancer", "tumour", "tumor"]),
    ("Maternity",           ["matern", "obstetric", "gynaec", "gynec", "women"]),
    ("Eye & ENT",           ["ophthalm", "ent", "eye", "ear", "otorhin"]),
    ("Trauma & Emergency",  ["trauma", "emergency"]),
    ("Dermatology",         ["dermat", "skin", "venere"]),
    ("Urology",             ["urolog", "urogen"]),
    ("Nephrology",          ["nephro", "kidney", "dialysis"]),
    ("Pulmonology",         ["pulmon", "respirat", "chest", "lung", "tb", "tuberc"]),
    ("Gastroenterology",    ["gastro", "digestive", "liver", "hepat"]),
    ("Multi-speciality",    ["multi", "general hospital", "district hospital", "teaching", "medical college"]),
]

# Sanity bounds for India.
LAT_MIN, LAT_MAX = 5.5, 38.5
LON_MIN, LON_MAX = 67.5, 98.5

# ── Name quality filters ─────────────────────────────────────────────────────
# OSM sometimes carries the hospital tag on plain businesses or unfinished
# facilities (e.g. an IT company tagged amenity=hospital), plus placeholder
# names like ".." or "1". These would show up as "hospitals that don't exist".
JUNK_NAME = re.compile(
    r"(under\s*construction|\bproposed\b|\bplanned\b|\babandoned|demolished|"
    r"infotech|\bcomputer|\bsoftware|cyber\s*cafe|mobile\s*repair|"
    r"\bhotel\b|\brestaurant|\bgrocery\b|\bshop\b|\bstore\b)",
    re.I,
)
# Words that at least claim to be a healthcare facility. An entry must
# contain one of these (after junk filtering) to survive — this drops
# mis-tagged objects such as campuses or companies.
HEALTH_HINT = re.compile(
    r"(hospital|\bhos|medical|\bmedic|health|clinic|nursing|polyclinic|dispensar|"
    r"physio|rehab|sanator|asylum|institute|centre|center|care|"
    r"\bphc\b|\bchc\b|\buhc\b|\besi\b|sub[- ]?cent|"
    r"\brh\b|\bdh\b|\bmch\b|\bgh\b|\binhs\b|"
    r"ayurved|arogya|homeo|dentis|dental|\beye\b|\bent\b|vision|optical|optometr|"
    r"surgery|maternity|foundation|memorial|\btrust\b|society|wellness|"
    r"diagnostic|laborator|infirmary|department|\bward\b|\bunit\b)",
    re.I,
)


ACRONYMS = {
    "aiims", "phc", "chc", "uhc", "esi", "esic", "ent", "icu", "dh", "rh", "mch",
    "gh", "inhs", "sdh", "ah", "dnb", "opd", "tb", "ayush", "nabh",
}


def capitalize_name(name):
    """Ensure every word in the hospital name starts with a capital letter,
    while preserving standard Indian medical acronyms (PHC, CHC, AIIMS, etc.)."""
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


def clean_name(name):
    """Trim obviously-bad OSM names; return None if it can't be salvaged."""
    # "Malabar Eye Hospital;Seventh Day English Medium School" -> first part.
    if ";" in name:
        name = name.split(";")[0].strip()
    name = re.sub(r"\s+", " ", name).strip(" ,.-")
    letters = sum(c.isalpha() for c in name)
    if len(name) < 4 or letters < 3:
        return None
    if JUNK_NAME.search(name):
        return None
    if not HEALTH_HINT.search(name):
        return None
    return capitalize_name(name)


def _haversine_km(lat1, lon1, lat2, lon2):
    p = math.pi / 180
    a = (0.5 - math.cos((lat2 - lat1) * p) / 2
         + math.cos(lat1 * p) * math.cos(lat2 * p)
         * (1 - math.cos((lon2 - lon1) * p)) / 2)
    return 12742 * math.asin(math.sqrt(a))


def _quality(row):
    """Prefer the more informative of two duplicate entries."""
    return (bool(row["beds"]), row["emergency"] == "True",
            bool(row["city"]), bool(row["state"]), len(row["name"]))


def dedupe(rows):
    """Same (normalized) hospital name within 500 m = same place; keep one,
    merging the best tags of each duplicate."""
    def norm(n):
        return re.sub(r"[^a-z0-9]", "", n.lower())

    by_name = {}
    kept = []
    dropped = 0
    for r in sorted(rows, key=_quality, reverse=True):
        k = norm(r["name"])
        match = None
        for cand in by_name.get(k, ()):
            if _haversine_km(float(r["latitude"]), float(r["longitude"]),
                              float(cand["latitude"]), float(cand["longitude"])) < 0.5:
                match = cand
                break
        if match is None:
            by_name.setdefault(k, []).append(r)
            kept.append(r)
        else:
            dropped += 1
            # Merge the best fields of the duplicate into the kept record.
            if r["beds"] > match["beds"]:
                match["beds"] = r["beds"]
            if r["emergency"] == "True":
                match["emergency"] = "True"
            if not match["city"] and r["city"]:
                match["city"] = r["city"]
            if not match["state"] and r["state"]:
                match["state"] = r["state"]
    return kept, dropped


def fetch_overpass(query, timeout=300):
    """Try each Overpass mirror in turn; return parsed JSON."""
    last_err = None
    for url in OVERPASS_MIRRORS:
        for attempt in (1, 2):
            try:
                print(f"  -> {url} (attempt {attempt})")
                data = urllib.parse.urlencode({"data": query}).encode()
                req = urllib.request.Request(
                    url, data=data,
                    headers={"User-Agent": "hospital-finder-ingest/1.0 (research project)"},
                )
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    return json.load(resp)
            # IncompleteRead/ConnectionReset during a ~50 MB download are
            # common on Overpass; anything network- or JSON-shaped retries.
            except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError,
                    json.JSONDecodeError, OSError, http.client.HTTPException) as e:
                last_err = e
                print(f"     failed: {type(e).__name__}: {e}")
                time.sleep(5 * attempt)
    raise SystemExit(f"Could not reach any Overpass mirror. Last error: {last_err}")


def _matches(text, keywords):
    """True if any keyword appears in text. Multi-word keywords use a plain
    substring match; single-word keywords must start a word (so 'ent' does
    not match 'centre', 'preventive', or 'patient')."""
    words = text.replace("-", " ").split()
    for kw in keywords:
        if " " in kw:
            if kw in text:
                return True
        elif any(w.startswith(kw) for w in words):
            return True
    return False


def map_speciality(tags):
    """Map OSM speciality tags (or free text) to one of the app's categories."""
    raw = (tags.get("healthcare:speciality") or tags.get("speciality")
           or tags.get("healthcare:specialization") or "").lower()
    if raw:
        for canonical, keywords in SPECIALITY_RULES:
            if _matches(raw, keywords):
                return canonical
        # A specific speciality we don't map still isn't "General".
        return "General"
    # Fall back on the hospital's own name hints.
    name = (tags.get("name") or "").lower()
    for canonical, keywords in SPECIALITY_RULES:
        if _matches(name, keywords):
            return canonical
    # District/CHC-style facilities are effectively general.
    return "General"


def to_int(value, default=0):
    """Parse OSM numeric tags that may be messy ('10', '10-20', '')."""
    if value is None:
        return default
    digits = "".join(c for c in str(value) if c.isdigit())
    return int(digits) if digits else default


def main():
    print("Fetching real hospital data for India from OpenStreetMap ...")
    payload = fetch_overpass(OVERPASS_QUERY)
    elements = payload.get("elements", [])
    print(f"  received {len(elements):,} OSM elements")

    rows, skipped = [], 0
    seen = set()
    for el in elements:
        tags = el.get("tags") or {}

        # Coordinate: nodes have lat/lon directly; ways/relations got `center`.
        if el["type"] == "node":
            lat, lon = el.get("lat"), el.get("lon")
        else:
            c = el.get("center") or {}
            lat, lon = c.get("lat"), c.get("lon")
        if lat is None or lon is None:
            skipped += 1
            continue
        if not (LAT_MIN <= lat <= LAT_MAX and LON_MIN <= lon <= LON_MAX):
            skipped += 1
            continue

        name = (tags.get("name") or "").strip()
        name = clean_name(name) if name else None
        if not name:
            skipped += 1
            continue

        # De-duplicate (an element can carry both amenity and healthcare tags
        # or appear in overlapping queries).
        key = (el["type"], el["id"])
        if key in seen:
            continue
        seen.add(key)

        emergency_raw = (tags.get("emergency") or "").strip().lower()
        has_emergency = emergency_raw in ("yes", "true", "24/7")

        rows.append({
            "name": name,
            "latitude": f"{lat:.6f}",
            "longitude": f"{lon:.6f}",
            "speciality": map_speciality(tags),
            "beds": to_int(tags.get("beds"), 0),
            "emergency": "True" if has_emergency else "False",
            "city": (tags.get("addr:city") or tags.get("addr:town") or "").strip(),
            "state": (tags.get("addr:state") or "").strip(),
            "source": "osm",
        })

    # Same hospital mapped twice (node + building, or a mapper duplicate).
    rows, dupes = dedupe(rows)

    # Stable output order: north-to-south keeps map rendering tidy.
    rows.sort(key=lambda r: (-float(r["latitude"]), float(r["longitude"])))

    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    n_emergency = sum(1 for r in rows if r["emergency"] == "True")
    n_beds = sum(1 for r in rows if r["beds"] > 0)
    n_city = sum(1 for r in rows if r["city"])
    print(f"\nWrote {len(rows):,} hospitals -> {OUTPUT_CSV}")
    print(f"  skipped {skipped:,} (missing/junk name, missing coords, out of bounds)")
    print(f"  merged  {dupes:,} duplicate mappings of the same place")
    print(f"  emergency dept: {n_emergency:,} ({n_emergency / max(len(rows), 1) * 100:.1f}%)")
    print(f"  has beds tag:   {n_beds:,} ({n_beds / max(len(rows), 1) * 100:.1f}%)")
    print(f"  has city tag:   {n_city:,} ({n_city / max(len(rows), 1) * 100:.1f}%)")
    print("\nData: © OpenStreetMap contributors (ODbL 1.0)")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
