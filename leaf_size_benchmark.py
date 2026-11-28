"""
Leaf Size Benchmark — finds the empirically ideal leaf_size
==============================================================
Builds the Ball Tree at multiple leaf_size values, times build +
search at each, and reports/plots which leaf_size minimizes total time.

Run: python leaf_size_benchmark.py
Requires: a hospital CSV in the same folder (india_hospitals_real.csv is
          preferred; india_hospitals_1m.csv is used as a fallback) and
          matplotlib installed (pip install -r requirements.txt)
"""

import math, csv, time, random
import matplotlib.pyplot as plt

# ── Same Ball Tree + Haversine as the main app ────────────────────────────────

def haversine(lat1, lon1, lat2, lon2):
    R = 6371
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = math.radians(lat2 - lat1), math.radians(lon2 - lon1)
    a = math.sin(dp/2)**2 + math.cos(p1)*math.cos(p2)*math.sin(dl/2)**2
    return 2 * R * math.asin(math.sqrt(a))

class BallTree:
    def __init__(self, points, leaf_size=20):
        self.leaf_size, self.height, self.total_nodes, self.leaf_count = leaf_size, 0, 0, 0
        self.root = self._build(points, 0)

    def _build(self, pts, depth):
        if not pts:
            return None
        self.total_nodes += 1
        self.height = max(self.height, depth)
        clat = sum(p["lat"] for p in pts) / len(pts)
        clon = sum(p["lon"] for p in pts) / len(pts)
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

    def range_search(self, qlat, qlon, r_km):
        out = []
        def go(n):
            if not n or haversine(qlat, qlon, n["plat"], n["plon"]) - n["radius"] > r_km:
                return
            if n["pts"] is not None:
                out.extend((d, p) for p in n["pts"] if (d := haversine(qlat, qlon, p["lat"], p["lon"])) <= r_km)
                return
            go(n["left"]); go(n["right"])
        go(self.root)
        return out

    def knn(self, qlat, qlon, k):
        import heapq
        heap = []
        def go(n):
            if not n:
                return
            worst = -heap[0][0] if heap else float("inf")
            if haversine(qlat, qlon, n["plat"], n["plon"]) - n["radius"] >= worst and len(heap) >= k:
                return
            if n["pts"] is not None:
                for p in n["pts"]:
                    d = haversine(qlat, qlon, p["lat"], p["lon"])
                    if len(heap) < k:
                        heapq.heappush(heap, (-d, p))
                    elif d < -heap[0][0]:
                        heapq.heapreplace(heap, (-d, p))
                return
            dl, dr = self._child_dist(qlat, qlon, n["left"]), self._child_dist(qlat, qlon, n["right"])
            if dl <= dr:
                go(n["left"]); go(n["right"])
            else:
                go(n["right"]); go(n["left"])
        go(self.root)
        return heap

# ── Load dataset (real OSM data preferred, synthetic fallback) ───────────────

import os
DATA_FILE = next((p for p in ("india_hospitals_real.csv", "india_hospitals_1m.csv")
                  if os.path.exists(p)), None)
if not DATA_FILE:
    raise SystemExit("No dataset found. Run: python ingest_real_data.py")

print(f"Loading {DATA_FILE} ...")
with open(DATA_FILE, encoding="utf-8") as f:
    hospitals = [{"lat": float(r["latitude"]), "lon": float(r["longitude"])}
                 for r in csv.DictReader(f)]
print(f"Loaded {len(hospitals):,} hospitals\n")

# ── Pick fixed test queries (same queries reused for every leaf_size) ────────
random.seed(7)
TEST_CITIES = [
    (12.9716, 77.5946),  # Bengaluru
    (19.0760, 72.8777),  # Mumbai
    (28.6139, 77.2090),  # Delhi
    (13.0827, 80.2707),  # Chennai
    (22.5726, 88.3639),  # Kolkata
]
RANGE_KM = 10.0
K_VAL    = 5
RUNS_PER_QUERY = 3   # repeat each query a few times, take the average

# ── Leaf sizes to test ────────────────────────────────────────────────────────
LEAF_SIZES = [5, 10, 15, 20, 30, 40, 50, 75, 100, 150, 200]

results = []

for leaf_size in LEAF_SIZES:
    print(f"Testing leaf_size = {leaf_size} ...")

    # 1. Build time
    t0 = time.perf_counter()
    tree = BallTree(hospitals, leaf_size)
    build_s = time.perf_counter() - t0

    # 2. Range search time (averaged over multiple cities and runs)
    range_times = []
    for (qlat, qlon) in TEST_CITIES:
        for _ in range(RUNS_PER_QUERY):
            t0 = time.perf_counter()
            tree.range_search(qlat, qlon, RANGE_KM)
            range_times.append((time.perf_counter() - t0) * 1000)  # ms
    avg_range_ms = sum(range_times) / len(range_times)

    # 3. kNN search time (averaged)
    knn_times = []
    for (qlat, qlon) in TEST_CITIES:
        for _ in range(RUNS_PER_QUERY):
            t0 = time.perf_counter()
            tree.knn(qlat, qlon, K_VAL)
            knn_times.append((time.perf_counter() - t0) * 1000)  # ms
    avg_knn_ms = sum(knn_times) / len(knn_times)

    # 4. Tree shape stats
    total_nodes = tree.total_nodes
    leaf_count  = tree.leaf_count
    height      = tree.height
    theoretical_height = math.ceil(math.log2(max(len(hospitals) / leaf_size, 1)))

    # 5. Combined score — what we're trying to minimize
    #    (build time amortizes over many queries, so weight it lightly)
    total_score = build_s * 0.1 + avg_range_ms / 1000 + avg_knn_ms / 1000

    results.append({
        "leaf_size": leaf_size, "build_s": build_s,
        "avg_range_ms": avg_range_ms, "avg_knn_ms": avg_knn_ms,
        "total_nodes": total_nodes, "leaf_count": leaf_count,
        "height": height, "theoretical_height": theoretical_height,
        "total_score": total_score,
    })

    print(f"  build={build_s:.3f}s  range={avg_range_ms:.3f}ms  knn={avg_knn_ms:.3f}ms  "
          f"height={height} (theory={theoretical_height})  nodes={total_nodes:,}")

# ── Find the best leaf_size ───────────────────────────────────────────────────

best = min(results, key=lambda r: r["total_score"])
print(f"\n{'='*60}")
print(f"BEST leaf_size found: {best['leaf_size']}")
print(f"  Build time:        {best['build_s']:.3f} s")
print(f"  Avg range search:  {best['avg_range_ms']:.3f} ms")
print(f"  Avg kNN search:    {best['avg_knn_ms']:.3f} ms")
print(f"  Tree height:       {best['height']} (theoretical: {best['theoretical_height']})")
print(f"{'='*60}\n")

# ── Save results to CSV for your report ───────────────────────────────────────

with open("leaf_size_benchmark_results.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
    writer.writeheader()
    writer.writerows(results)
print("Saved detailed results to leaf_size_benchmark_results.csv")

# ── Plot the results ───────────────────────────────────────────────────────────

leaf_sizes   = [r["leaf_size"] for r in results]
build_times  = [r["build_s"] for r in results]
range_times  = [r["avg_range_ms"] for r in results]
knn_times    = [r["avg_knn_ms"] for r in results]
heights      = [r["height"] for r in results]

fig, axes = plt.subplots(2, 2, figsize=(13, 9))
fig.suptitle(f"Ball Tree Performance vs Leaf Size ({len(hospitals):,} hospitals)", fontsize=14, fontweight="bold")

ax = axes[0, 0]
ax.plot(leaf_sizes, build_times, marker="o", color="#2563EB")
ax.set_xlabel("Leaf size"); ax.set_ylabel("Build time (s)")
ax.set_title("Build Time"); ax.grid(alpha=0.3)

ax = axes[0, 1]
ax.plot(leaf_sizes, range_times, marker="o", color="#16A34A", label="Range search")
ax.plot(leaf_sizes, knn_times, marker="s", color="#EA580C", label="k-NN search")
ax.set_xlabel("Leaf size"); ax.set_ylabel("Search time (ms)")
ax.set_title("Search Time"); ax.legend(); ax.grid(alpha=0.3)

ax = axes[1, 0]
ax.plot(leaf_sizes, heights, marker="o", color="#7C3AED")
ax.set_xlabel("Leaf size"); ax.set_ylabel("Tree height")
ax.set_title("Tree Height vs Leaf Size"); ax.grid(alpha=0.3)

ax = axes[1, 1]
scores = [r["total_score"] for r in results]
ax.plot(leaf_sizes, scores, marker="o", color="#DC2626")
ax.axvline(best["leaf_size"], color="gray", linestyle="--", alpha=0.6,
           label=f"Best: leaf_size={best['leaf_size']}")
ax.set_xlabel("Leaf size"); ax.set_ylabel("Combined score (lower = better)")
ax.set_title("Overall Score (Build + Search)"); ax.legend(); ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig("leaf_size_benchmark_plot.png", dpi=150)
print("Saved plot to leaf_size_benchmark_plot.png")
plt.show()
