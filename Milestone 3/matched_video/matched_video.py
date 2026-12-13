#!/usr/bin/env python3
"""Video matched-rate comparison, PROTOCOL.md Sections 4 and 5, amendment A9.

Per neural point (width, bits, seed): the x265 PSNR is interpolated linearly
against log10(rate) between measured x265 points, evaluated at the neural
file's actual rate. No extrapolation: a rate outside the measured x265 range
is "unsupported" (counted, never dropped). delta = neural PSNR - x265 PSNR.
Aggregation over seeds 42-44: mean and SAMPLE std over the supported seeds,
with the number of supported seeds stated (n of 3).

Secondary summary: rate ratio = neural rate / x265 rate at the neural PSNR
(log-rate interpolated between measured x265 points, supported only if the
neural PSNR lies inside the measured x265 PSNR range).

Comparisons:
  primary   : neural compact file (82-byte header)  vs NO-SEI x265 grid
  secondary : neural compact file (82-byte header)  vs SEI x265 grid
  ec        : entropy-coded neural file (ec_bytes)  vs NO-SEI x265 grid (ablation)
x265 grids: orig12 (original 12 CRFs), refined16 (A2), full18 (A8).
"""
import argparse
import csv
from pathlib import Path

import numpy as np

PIX = 30 * 180 * 240
ORIG12 = {10, 12, 14, 16, 18, 20, 25, 30, 35, 40, 45, 51}
GRIDS = ["orig12", "refined16", "full18"]


def read(path):
    return list(csv.DictReader(open(path)))


def load_points(paths):
    pts = {}
    for p in paths:
        for r in read(p):
            pts[int(r["crf"])] = (8 * float(r["bytes"]) / PIX, float(r["psnr_db"]))
    return pts


def build_grids(main, extra):
    m = load_points([main])
    e = load_points([main, extra])
    return {"orig12": {k: v for k, v in m.items() if k in ORIG12},
            "refined16": m, "full18": e}


def psnr_at_rate(points, rate):
    pts = sorted(points.values())
    xs = np.array([p[0] for p in pts])
    ys = np.array([p[1] for p in pts])
    if rate < xs[0] or rate > xs[-1]:
        return None
    return float(np.interp(np.log10(rate), np.log10(xs), ys))


def rate_at_psnr(points, psnr):
    pts = sorted(points.values(), key=lambda p: p[1])
    xs = np.array([p[0] for p in pts])
    ps = np.array([p[1] for p in pts])
    if psnr < ps[0] or psnr > ps[-1]:
        return None
    return float(10 ** np.interp(psnr, ps, np.log10(xs)))


def sd(v):
    return float(np.std(v, ddof=1)) if len(v) >= 2 else ""


def cell(vals, total, signed=True):
    if not vals:
        return f"unsupported (0/{total})"
    s = f"±{np.std(vals, ddof=1):.2f}" if len(vals) >= 2 else ""
    f = f"{np.mean(vals):+.2f}" if signed else f"{np.mean(vals):.2f}"
    return f"{f}{s} ({len(vals)}/{total})"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--neural", required=True, help="video_final_results.csv")
    ap.add_argument("--entropy", required=True, help="entropy_final/results.csv")
    ap.add_argument("--sei", required=True, help="x265 v2 grid csv (SEI, 16 CRFs)")
    ap.add_argument("--sei-extra", required=True, help="x265 CRF 37/38 csv (SEI)")
    ap.add_argument("--nosei", required=True, help="x265 no-SEI grid csv (16 CRFs)")
    ap.add_argument("--nosei-extra", required=True, help="x265 CRF 37/38 csv (no SEI)")
    ap.add_argument("--out", default="matched_video")
    a = ap.parse_args()

    final = read(a.neural)
    ec = read(a.entropy)
    bad = [r for r in final if r["header_format"] != "compact" or int(r["header_bytes"]) != 82]
    print(f"neural rows: {len(final)}; not compact/82-byte header: {len(bad)}")
    key = lambda r: (int(r["width"]), int(r["bits"]), int(r["seed"]))
    fmap = {key(r): r for r in final}
    mism = 0
    for r in ec:
        f = fmap.get(key(r))
        if f is None or int(f["file_bytes"]) != int(r["raw_bytes"]) \
                or abs(float(f["psnr_db"]) - float(r["psnr_db"])) > 1e-3:
            mism += 1
    print(f"entropy rows: {len(ec)}; lossless failures: "
          f"{sum(r['lossless'] != 'True' for r in ec)}; raw-size/PSNR mismatches vs final: {mism}")

    neural = {
        "primary": [(key(r), int(r["file_bytes"]), float(r["psnr_db"])) for r in final],
        "secondary": [(key(r), int(r["file_bytes"]), float(r["psnr_db"])) for r in final],
        "ec": [(key(r), int(r["ec_bytes"]), float(r["psnr_db"])) for r in ec],
    }
    gsei = build_grids(a.sei, a.sei_extra)
    gnos = build_grids(a.nosei, a.nosei_extra)
    for name, g in (("SEI", gsei), ("no-SEI", gnos)):
        print(f"x265 {name} grid sizes:", {k: len(v) for k, v in g.items()})
    base = {"primary": gnos, "secondary": gsei, "ec": gnos}

    configs = sorted({(k[0], k[1]) for k, _, _ in neural["primary"]})
    per_seed, summary, stats = [], [], {}
    for comp in ("primary", "secondary", "ec"):
        for gname in GRIDS:
            pts = base[comp][gname]
            for w, b in configs:
                rows = [x for x in neural[comp] if x[0][0] == w and x[0][1] == b]
                deltas, ratios, rates, psnrs = [], [], [], []
                for (k, nbytes, psnr) in rows:
                    rate = 8 * nbytes / PIX
                    m = psnr_at_rate(pts, rate)
                    xr = rate_at_psnr(pts, psnr)
                    d = None if m is None else psnr - m
                    ratio = None if xr is None else rate / xr
                    if d is not None:
                        deltas.append(d)
                    if ratio is not None:
                        ratios.append(ratio)
                    rates.append(rate)
                    psnrs.append(psnr)
                    per_seed.append({"comparison": comp, "grid": gname, "width": w, "bits": b,
                                     "seed": k[2], "neural_bpp": rate, "neural_psnr": psnr,
                                     "x265_psnr_at_rate": "unsupported" if m is None else m,
                                     "delta_db": "unsupported" if d is None else d,
                                     "x265_bpp_at_psnr": "unsupported" if xr is None else xr,
                                     "rate_ratio": "unsupported" if ratio is None else ratio})
                stats[(comp, gname, w, b)] = (deltas, ratios, len(rows), rates, psnrs)
                summary.append({"comparison": comp, "grid": gname, "width": w, "bits": b,
                                "seeds": len(rows), "supported_delta": len(deltas),
                                "mean_neural_bpp": float(np.mean(rates)),
                                "mean_neural_psnr": float(np.mean(psnrs)),
                                "mean_delta_db": float(np.mean(deltas)) if deltas else "",
                                "std_delta_db": sd(deltas),
                                "supported_ratio": len(ratios),
                                "mean_rate_ratio": float(np.mean(ratios)) if ratios else "",
                                "std_rate_ratio": sd(ratios)})

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, data in (("matched_video_per_seed.csv", per_seed),
                       ("matched_video_summary.csv", summary)):
        with open(out / name, "w", newline="") as f:
            wtr = csv.DictWriter(f, fieldnames=list(data[0]))
            wtr.writeheader()
            wtr.writerows(data)

    for comp in ("primary", "secondary", "ec"):
        print(f"\n[{comp}] delta PSNR (neural - x265) in dB, mean±sample std over supported seeds (n/3)")
        print("width bits | n.bpp  n.PSNR | " + " | ".join(f"{g:^22}" for g in GRIDS))
        for w, b in configs:
            _, _, tot, rates, psnrs = stats[(comp, "full18", w, b)]
            cells = [cell(stats[(comp, g, w, b)][0], tot) for g in GRIDS]
            print(f"{w:>5} {b:>4} | {np.mean(rates):.4f} {np.mean(psnrs):6.2f} | "
                  + " | ".join(f"{c:^22}" for c in cells))
        print(f"[{comp}] rate ratio = neural rate / x265 rate at same PSNR (<1 favours neural)")
        for w, b in configs:
            tot = stats[(comp, "full18", w, b)][2]
            cells = [cell(stats[(comp, g, w, b)][1], tot, signed=False) for g in GRIDS]
            print(f"{w:>5} {b:>4} | " + " | ".join(f"{c:^22}" for c in cells))
    print(f"\nwrote {out / 'matched_video_summary.csv'} and {out / 'matched_video_per_seed.csv'}")


if __name__ == "__main__":
    main()
