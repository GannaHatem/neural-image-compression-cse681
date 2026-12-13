#!/usr/bin/env python3
"""PROTOCOL.md amendment A14: matched-rate table, Fourier video model beside SIREN.

Matching functions are imported unchanged from matched_video/matched_video.py
(A9). The SIREN values are recomputed and must equal the committed summary,
otherwise nothing is written.
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
M3 = HERE.parent
sys.path.insert(0, str(M3 / "matched_video"))
import matched_video as mv  # noqa: E402

VB = M3 / "videoBaseline"


def summarise(rows, grids):
    out = {}
    for comp, base in grids.items():
        for gname in mv.GRIDS:
            for w, b in sorted({(int(r["width"]), int(r["bits"])) for r in rows}):
                deltas, ratios, rates, psnrs = [], [], [], []
                for r in (x for x in rows if int(x["width"]) == w and int(x["bits"]) == b):
                    rate = 8 * int(r["file_bytes"]) / mv.PIX
                    psnr = float(r["psnr_db"])
                    m = mv.psnr_at_rate(base[gname], rate)
                    xr = mv.rate_at_psnr(base[gname], psnr)
                    if m is not None:
                        deltas.append(psnr - m)
                    if xr is not None:
                        ratios.append(rate / xr)
                    rates.append(rate)
                    psnrs.append(psnr)
                out[(comp, gname, w, b)] = dict(deltas=deltas, ratios=ratios, n=len(rates),
                                                bpp=np.mean(rates), psnr=np.mean(psnrs))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fourier", type=Path, default=HERE / "results_final" / "results.csv")
    ap.add_argument("--siren", type=Path, default=M3 / "videoCodec/results_final/video_final_results.csv")
    ap.add_argument("--out", type=Path, default=HERE / "matched")
    a = ap.parse_args()

    grids = {"primary": mv.build_grids(VB / "m3_video_baseline_noinfo_full/x265_results.csv",
                                       VB / "m3_video_baseline_noinfo_extra/x265_results.csv"),
             "secondary": mv.build_grids(VB / "m3_video_baseline_v2/x265_results.csv",
                                         VB / "m3_video_baseline_v2_extra/x265_results.csv")}
    models = {"SIREN": summarise(mv.read(a.siren), grids),
              "Fourier": summarise(mv.read(a.fourier), grids)}

    committed = mv.read(M3 / "matched_video/matched_video/matched_video_summary.csv")
    bad = checked = 0
    for r in committed:
        if r["comparison"] not in grids:
            continue
        s = models["SIREN"][(r["comparison"], r["grid"], int(r["width"]), int(r["bits"]))]
        mine = float(np.mean(s["deltas"])) if s["deltas"] else None
        theirs = float(r["mean_delta_db"]) if r["mean_delta_db"] else None
        checked += 1
        if (mine is None) != (theirs is None) or (mine is not None and abs(mine - theirs) > 1e-9):
            bad += 1
    print(f"SIREN check against committed summary: {checked - bad}/{checked} rows equal")
    if bad or not checked:
        raise SystemExit("STOP, nothing written.")
    if a.out.exists():
        raise SystemExit(f"{a.out} already exists; nothing is overwritten.")

    rows = []
    for model, stats in models.items():
        for (comp, gname, w, b), s in stats.items():
            d, q = s["deltas"], s["ratios"]
            rows.append(dict(model=model, comparison=comp, grid=gname, width=w, bits=b, seeds=s["n"],
                             supported_delta=len(d), mean_neural_bpp=s["bpp"], mean_neural_psnr=s["psnr"],
                             mean_delta_db=np.mean(d) if d else "", std_delta_db=mv.sd(d),
                             supported_ratio=len(q), mean_rate_ratio=np.mean(q) if q else "",
                             std_rate_ratio=mv.sd(q)))
    a.out.mkdir(parents=True)
    with open(a.out / "matched_video_fourier_summary.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    for comp in grids:
        print(f"\n[{comp}] full18 grid; delta = neural - x265 (dB), mean±sd (supported seeds/3)")
        print("model   width bits |   bpp   PSNR  |       delta        |     rate ratio")
        for w, b in sorted({(k[2], k[3]) for k in models["Fourier"]}):
            for model, stats in models.items():
                s = stats[(comp, "full18", w, b)]
                print(f"{model:<7} {w:>5} {b:>4} | {s['bpp']:.4f} {s['psnr']:6.2f} | "
                      f"{mv.cell(s['deltas'], s['n']):^18} | {mv.cell(s['ratios'], s['n'], signed=False)}")
    print(f"\nwrote {a.out / 'matched_video_fourier_summary.csv'} (all three grids)")


if __name__ == "__main__":
    main()
