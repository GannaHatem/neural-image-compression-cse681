#!/usr/bin/env python3
"""PROTOCOL.md amendment A13: extra JPEG points for the Kodak matched-rate check.

Step 1: re-encode the original M2 grid (4:4:4) and require the same file sizes and
        PSNR as jpeg_all.csv. If anything differs, stop before writing any file.
Step 2: encode the new points. Settings are those of m2_codec.py: Pillow,
        format JPEG, quality, subsampling; nothing else is set.
"""
import argparse, csv, io, math, time
from pathlib import Path

import numpy as np
import PIL
from PIL import Image, features

OLD_Q = [1, 3, 5, 10, 20, 30, 50, 70, 90]
NEW_444 = [2, 4, 6, 7, 8, 9]
GRID_420 = list(range(1, 11)) + [20, 30, 50, 70, 90]
COLUMNS = ["image", "quality", "bpp", "psnr_db", "file_bytes", "encode_seconds"]


def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else 10 * math.log10(255 ** 2 / mse)


def encode(name, reference, quality, subsampling):
    h, w = reference.shape[:2]
    buf = io.BytesIO()
    start = time.perf_counter()
    Image.fromarray(reference).save(buf, format="JPEG", quality=quality, subsampling=subsampling)
    seconds = time.perf_counter() - start
    raw = buf.getvalue()
    decoded = np.array(Image.open(io.BytesIO(raw)).convert("RGB"))
    return dict(image=name, quality=quality, bpp=8 * len(raw) / (w * h),
                psnr_db=psnr(reference, decoded), file_bytes=len(raw), encode_seconds=seconds)


def write(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {path} ({len(rows)} rows)")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--m2-csv", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.out.exists():
        raise SystemExit(f"{a.out} already exists; nothing is overwritten. Choose a new --out.")

    old = list(csv.DictReader(a.m2_csv.open()))
    old_by_key = {(r["image"], int(float(r["quality"]))): r for r in old}
    names = sorted({r["image"] for r in old})
    print(f"Pillow {PIL.__version__}, libjpeg {features.version_codec('jpg')}, {len(names)} images")

    refs = {}
    for name in names:
        with Image.open(a.dataset / f"{name}.png") as im:
            refs[name] = np.array(im.convert("RGB"))

    bad = []
    for name in names:
        for q in OLD_Q:
            new, ref = encode(name, refs[name], q, 0), old_by_key[(name, q)]
            if new["file_bytes"] != int(float(ref["file_bytes"])) or abs(new["psnr_db"] - float(ref["psnr_db"])) > 1e-9:
                bad.append((name, q))
    total = len(names) * len(OLD_Q)
    print(f"reproduction check: {total - len(bad)}/{total} original records identical")
    if bad:
        raise SystemExit(f"STOP, nothing written. First mismatches: {bad[:5]}")

    new444 = [encode(n, refs[n], q, 0) for n in names for q in NEW_444]
    new420 = [encode(n, refs[n], q, 2) for n in names for q in GRID_420]
    merged = [{k: r[k] for k in COLUMNS} for r in old] + new444
    merged.sort(key=lambda r: (r["image"], float(r["quality"])))

    a.out.mkdir(parents=True)
    write(a.out / "jpeg444_new.csv", new444)
    write(a.out / "jpeg444_refined.csv", merged)
    write(a.out / "jpeg420.csv", new420)


if __name__ == "__main__":
    main()
