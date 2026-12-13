#!/usr/bin/env python3
"""Combined image + video results table (report Table 'main').

Joins the two matched-rate summaries, primary columns only (A7, A9):
  images: compact 82-byte neural files vs no-SEI HEVC, JPEG 4:4:4 and JPEG 4:2:0
          (24 Kodak images; 4:2:0 added by A13)
  video : compact 82-byte neural files vs no-SEI x265 (one patch, 3 seeds)
Every delta carries its supported-count (n/24 for images, n/3 for video), so
unsupported points stay visible. Nothing is recomputed here.

Two LaTeX files are written: the main table (default 8-bit weights, the
compromise fixed in the M2 report) and the full table with every bit setting,
which belongs in the appendix with the same columns.
"""
import argparse
import csv
from pathlib import Path


def read(p):
    return list(csv.DictReader(open(p)))


def num(x):
    return None if x in ("", None) else float(x)


def delta(d, n, tot, sd=None):
    if d is None:
        return f"unsupported ({n}/{tot})"
    s = f"${d:+.2f}$"
    if sd is not None:
        s += f" $\\pm$ {sd:.2f}"
    return f"{s} ({n}/{tot})"


def ratio(r, n, tot, sd=None):
    if r is None:
        return f"unsupported ({n}/{tot})"
    s = f"{r:.2f}"
    if sd is not None:
        s += f" $\\pm$ {sd:.2f}"
    return f"{s} ({n}/{tot})"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--images", required=True, help="matched_images_summary.csv")
    ap.add_argument("--images420", required=True,
                    help="matched_images_summary.csv from the JPEG 4:2:0 run (A13)")
    ap.add_argument("--video", required=True, help="matched_video_summary.csv")
    ap.add_argument("--video-fourier", required=True,
                    help="matched_video_fourier_summary.csv (A14)")
    ap.add_argument("--grid", default="full18", help="x265 grid used for video (default full18)")
    ap.add_argument("--main-bits", type=int, default=8)
    ap.add_argument("--out", default="combined_table")
    a = ap.parse_args()

    img = [r for r in read(a.images) if r["column"] == "primary"]
    img420 = [r for r in read(a.images420) if r["column"] == "primary" and r["baseline"] == "JPEG"]
    vid = [r for r in read(a.video) if r["comparison"] == "primary" and r["grid"] == a.grid]

    four = [r for r in read(a.video_fourier)
            if r["model"] == "Fourier" and r["comparison"] == "primary" and r["grid"] == a.grid]

    rows = []  # dicts for csv + tex
    for w, b in sorted({(int(r["width"]), int(r["bits"])) for r in img}):
        h = next(r for r in img if r["baseline"] == "HEVC" and int(r["width"]) == w and int(r["bits"]) == b)
        j = next(r for r in img if r["baseline"] == "JPEG" and int(r["width"]) == w and int(r["bits"]) == b)
        c = next(r for r in img420 if int(r["width"]) == w and int(r["bits"]) == b)
        rows.append({"domain": "image", "model": f"Fourier MLP w{w}, {b}-bit", "width": w, "bits": b,
                     "bpp": float(h["mean_neural_bpp"]), "psnr": float(h["mean_neural_psnr"]),
                     "vs_hevc": delta(num(h["mean_delta_db"]), h["supported"], h["images"]),
                     "vs_jpeg": delta(num(j["mean_delta_db"]), j["supported"], j["images"]),
                     "vs_jpeg420": delta(num(c["mean_delta_db"]), c["supported"], c["images"]),
                     "ratio": "--"})
    for name, src in (("SIREN", vid), ("Fourier", four)):
      for w, b in sorted({(int(r["width"]), int(r["bits"])) for r in src}):
        v = next(r for r in src if int(r["width"]) == w and int(r["bits"]) == b)
        rows.append({"domain": "video", "model": f"{name} w{w}, {b}-bit", "width": w, "bits": b,
                     "bpp": float(v["mean_neural_bpp"]), "psnr": float(v["mean_neural_psnr"]),
                     "vs_hevc": delta(num(v["mean_delta_db"]), v["supported_delta"], v["seeds"],
                                      num(v["std_delta_db"])),
                     "vs_jpeg": "--",
                     "vs_jpeg420": "--",
                     "ratio": ratio(num(v["mean_rate_ratio"]), v["supported_ratio"], v["seeds"],
                                    num(v["std_rate_ratio"]))})

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(str(out) + ".csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)

    def tex(selected):
        L = ["\\begin{tabular}{@{}lrrllll@{}}", "\\toprule",
             "\\textbf{Model} & \\textbf{bpp} & \\textbf{PSNR (dB)} & "
             "\\textbf{$\\Delta$ vs HEVC/x265 (dB)} & \\textbf{$\\Delta$ vs JPEG 4:4:4 (dB)} & "
             "\\textbf{$\\Delta$ vs JPEG 4:2:0 (dB)} & "
             "\\textbf{rate ratio vs x265} \\\\"]
        heads = {"image": "Images: 24 Kodak, mean over images (HEVC-intra without SEI)",
                 "video": "Video: one 30-frame 240$\\times$180 patch, mean $\\pm$ sample sd over 3 seeds (x265 without SEI)"}
        for dom in ("image", "video"):
            part = [r for r in selected if r["domain"] == dom]
            if not part:
                continue
            L += ["\\midrule", f"\\multicolumn{{7}}{{@{{}}l}}{{\\textit{{{heads[dom]}}}}} \\\\"]
            for r in part:
                L.append(f"{r['model']} & {r['bpp']:.4f} & {r['psnr']:.2f} & {r['vs_hevc']} & "
                         f"{r['vs_jpeg']} & {r['vs_jpeg420']} & {r['ratio']} \\\\")
        L += ["\\bottomrule", "\\end{tabular}"]
        return "\n".join(L) + "\n"

    Path(str(out) + "_main.tex").write_text(tex([r for r in rows if r["bits"] == a.main_bits]))
    Path(str(out) + "_all.tex").write_text(tex(rows))
    for r in rows:
        print(f"{r['model']:<26} {r['bpp']:.4f} bpp {r['psnr']:6.2f} dB | HEVC/x265 {r['vs_hevc']:<34} | "
              f"4:4:4 {r['vs_jpeg']:<22} | 4:2:0 {r['vs_jpeg420']:<22} | ratio {r['ratio']}")
    print(f"\nwrote {out}.csv, {out}_main.tex ({a.main_bits}-bit rows), {out}_all.tex")


if __name__ == "__main__":
    main()
