#!/usr/bin/env python3
"""PROTOCOL.md amendment A13: matched-rate comparison against three JPEG grids.

Runs matched_images.py (unchanged) once per grid, then tabulates the JPEG rows.
Run from the repository root.
"""
import csv, subprocess, sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
M2 = REPO / "Milestone 2"
M3 = REPO / "Milestone 3"
FINER = Path(__file__).resolve().parent
OUT = FINER / "jpeg_coverage" / "matched"
GRIDS = [("444_original", M2 / "jpeg_all.csv"),
         ("444_refined", FINER / "jpeg_coverage" / "results" / "jpeg444_refined.csv"),
         ("420", FINER / "jpeg_coverage" / "results" / "jpeg420.csv")]


def main():
    if OUT.exists():
        raise SystemExit(f"{OUT} already exists; nothing is overwritten.")
    per = {}
    for tag, path in GRIDS:
        subprocess.run([sys.executable, str(M3 / "matched_images" / "matched_images.py"),
                        "--neural", str(M3 / "image_entropy/w64_hdr82/results.csv"),
                        str(M3 / "image_entropy/w32_w128_hdr82/results.csv"),
                        "--hevc-sei", str(M2 / "hevc_all.csv"),
                        "--hevc-nosei", str(M2 / "results_hevc_m2_noinfo/hevc_all.csv"),
                        "--jpeg", str(path), "--out", str(OUT / tag)],
                       check=True, stdout=subprocess.DEVNULL)
        for r in csv.DictReader(open(OUT / tag / "matched_images_per_image.csv")):
            if r["baseline"] != "JPEG":
                continue
            key = (r["column"], int(r["width"]), int(r["bits"]))
            deltas = per.setdefault(key, {t: {} for t, _ in GRIDS})[tag]
            if r["delta_db"] != "unsupported":
                deltas[r["image"]] = float(r["delta_db"])

    rows = []
    for (column, w, b), by_grid in sorted(per.items()):
        common = set.intersection(*(set(d) for d in by_grid.values()))
        for tag, _ in GRIDS:
            d = by_grid[tag]
            rows.append(dict(column=column, width=w, bits=b, jpeg_grid=tag, supported=len(d),
                             mean_delta_db=np.mean(list(d.values())) if d else "",
                             images_neural_higher=sum(v > 0 for v in d.values()),
                             common_images=len(common),
                             mean_delta_common_db=np.mean([d[i] for i in common]) if common else ""))
    with open(OUT / "jpeg_comparison.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    fmt = lambda v: "   --" if v == "" else f"{v:+.2f}"
    print("column    width bits grid          supported mean_delta higher | common delta_common")
    for r in rows:
        print(f"{r['column']:<9} {r['width']:>5} {r['bits']:>4} {r['jpeg_grid']:<13} "
              f"{r['supported']:>6}/24 {fmt(r['mean_delta_db']):>10} {r['images_neural_higher']:>6} | "
              f"{r['common_images']:>6} {fmt(r['mean_delta_common_db']):>12}")
    print(f"\nwrote {OUT / 'jpeg_comparison.csv'}")


if __name__ == "__main__":
    main()
