#!/usr/bin/env python3
"""Appendix table for PROTOCOL.md A13: all configurations, both neural columns,
all three JPEG grids.

Reads jpeg_comparison.csv and only formats it; nothing is recomputed.
Each cell: mean neural-minus-JPEG difference in dB (supported images, images
where the neural codec is higher). The last column is the mean over the images
supported by all three grids.
"""
import argparse
import csv
from pathlib import Path

GRIDS = ["444_original", "444_refined", "420"]


def num(x):
    return "--" if x == "" else f"${float(x):+.2f}$"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--comparison", required=True, help="jpeg_comparison.csv")
    ap.add_argument("--out", required=True, help="output .tex file")
    a = ap.parse_args()

    rows = {(r["column"], int(r["width"]), int(r["bits"]), r["jpeg_grid"]): r
            for r in csv.DictReader(open(a.comparison))}
    configs = sorted({(w, b) for _, w, b, _ in rows})

    L = [r"\begin{tabular}{@{}lllll@{}}", r"\toprule",
         r"\textbf{Model} & \textbf{4:4:4 original} & \textbf{4:4:4 refined} & \textbf{4:2:0} "
         r"& \textbf{Common images: $n$; orig / ref / 4:2:0} \\"]
    for column, title in (("primary", "Primary: compact neural files"),
                          ("secondary", "Secondary: M2 JSON-header neural files")):
        L += [r"\midrule", rf"\multicolumn{{5}}{{@{{}}l}}{{\textit{{{title}}}}} \\"]
        for w, b in configs:
            cells = [rows[(column, w, b, g)] for g in GRIDS]
            text = [f"{num(c['mean_delta_db'])} ({c['supported']}, {c['images_neural_higher']})"
                    for c in cells]
            n = int(cells[0]["common_images"])
            common = "--" if n == 0 else f"{n}; " + " / ".join(num(c["mean_delta_common_db"]) for c in cells)
            L.append(f"w{w}, {b}-bit & " + " & ".join(text) + f" & {common}" + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(L) + "\n")
    print(f"wrote {out} ({2 * len(configs)} rows)")


if __name__ == "__main__":
    main()
