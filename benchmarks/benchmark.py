"""Forward time of each implementation as the sequence grows (fixed window).  python benchmarks/benchmark.py"""
import csv
import statistics
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from windowattn import alibi_slopes, full_masked, gather_window, unfold_window  # noqa: E402

B, H, D, W, REPS = 1, 4, 32, 64, 15
dev = "cuda" if torch.cuda.is_available() else "cpu"
tau, slopes = torch.ones(H, device=dev), alibi_slopes(H).to(dev)
rows = []
for L in (256, 512, 1024, 2048, 4096):
    q, x = torch.randn(B, H, L, D, device=dev), torch.randn(B, H, L, D, device=dev)
    row = {"length": L}
    for name, fn in (("full", full_masked), ("unfold", unfold_window), ("gather", gather_window)):
        times = []
        with torch.no_grad():
            for i in range(REPS + 3):
                if dev == "cuda":
                    torch.cuda.synchronize()
                t = time.perf_counter()
                fn(q, x, W, tau, slopes)
                if dev == "cuda":
                    torch.cuda.synchronize()
                if i >= 3:
                    times.append(time.perf_counter() - t)
        row[name + "_ms"] = round(1e3 * statistics.median(times), 2)
    rows.append(row)
    print(row)
with open(ROOT / f"results/benchmark_{dev}.csv", "w", newline="") as f:
    w = csv.DictWriter(f, rows[0])
    w.writeheader()
    w.writerows(rows)
