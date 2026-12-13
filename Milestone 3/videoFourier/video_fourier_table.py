#!/usr/bin/env python3
"""Appendix tables for PROTOCOL.md A14: SIREN and Fourier video models, all
widths and bit depths, all three x265 grids.

Reads matched_video_fourier_summary.csv and only formats it. One table for the
primary comparison (x265 without SEI) and one for the secondary (with SEI).
Cells: mean +- sample sd (supported seeds out of 3).
"""
import argparse
import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent


def cell(mean, sd, n, signed):
    if mean == "":
        return f"-- ({n}/3)"
    value = f"{float(mean):+.2f}" if signed else f"{float(mean):.2f}"
    spread = f" \\pm {float(sd):.2f}" if sd != "" else ""
    return f"${value}{spread}$ ({n}/3)"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--summary", type=Path, default=HERE / "matched" / "matched_video_fourier_summary.csv")
    ap.add_argument("--out-dir", type=Path, default=HERE.parent / "figures")
    a = ap.parse_args()

    rows = list(csv.DictReader(open(a.summary)))
    grids = list(dict.fromkeys(r["grid"] for r in rows))
    key = {(r["comparison"], r["grid"], r["model"], int(r["width"]), int(r["bits"])): r for r in rows}
    configs = sorted({(int(r["width"]), int(r["bits"])) for r in rows})

    for comp in ("primary", "secondary"):
        names = [g.replace("_", r"\_") for g in grids]
        L = [r"\begin{tabular}{@{}l" + "l" * (2 * len(grids)) + r"@{}}", r"\toprule",
             r"\textbf{Model} & " + " & ".join(rf"\textbf{{$\Delta$ dB, {g}}}" for g in names)
             + " & " + " & ".join(rf"\textbf{{rate ratio, {g}}}" for g in names) + r" \\",
             r"\midrule"]
        for w, b in configs:
            for model in ("SIREN", "Fourier"):
                c = [key[(comp, g, model, w, b)] for g in grids]
                d = [cell(r["mean_delta_db"], r["std_delta_db"], r["supported_delta"], True) for r in c]
                q = [cell(r["mean_rate_ratio"], r["std_rate_ratio"], r["supported_ratio"], False) for r in c]
                L.append(f"{model} w{w}, {b}-bit & " + " & ".join(d + q) + r" \\")
        L += [r"\bottomrule", r"\end{tabular}"]
        out = a.out_dir / f"video_fourier_table_{comp}.tex"
        out.write_text("\n".join(L) + "\n")
        print(f"wrote {out} ({2 * len(configs)} rows, grids: {', '.join(grids)})")


if __name__ == "__main__":
    main()
