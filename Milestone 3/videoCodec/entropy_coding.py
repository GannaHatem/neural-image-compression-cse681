#!/usr/bin/env python3
"""Lossless entropy-coding ablation for the quantized SIREN bitstreams (VNR2).

The ablation changes exactly one thing: how the already-quantized weight symbols
are written to bytes. The quantized symbols, the header fields and therefore the
decoded video (and its PSNR) are identical to the raw VNR2 file; only the size
changes. The result is verified byte-for-byte: encode -> decode -> rebuild the
VNR2 file and compare it with the original.

Entropy coder (VNR3 format), in the spirit of C3's per-layer Laplace model:
  * each tensor is coded either "raw" (uniform over 2^bits symbols) or with a
    zero-mean Laplace model with one float16 scale per tensor; the encoder picks
    whichever is cheaper (including the 2-byte scale) and records the choice in
    a one-byte mask;
  * all tensors go through one 48-bit arithmetic coder.

VNR3 layout: "VNR3" | 14-byte fixed header (as VNR2) | 8 x (lo, hi) float32 |
mask byte | float16 scale per modeled tensor | arithmetic-coded stream.

Usage
  python entropy_coding.py video_codec_results --out entropy_results \
      --results-csv video_codec_results/results.csv
  python entropy_coding.py a.vnr b.vnr --out entropy_results
  python entropy_coding.py --decode entropy_results/vnc/w64_b8_lr0.001_s42.vnc \
      --decoded-out decoded.npy          (needs video_codec.py next to this file)

Outputs in --out: results.csv, summary.txt and vnc/*.vnc (the real compressed files).
Decoding is deterministic on one machine; the probability tables use float64 exp(),
so cross-platform bit-exactness is not guaranteed.
"""
import argparse
import csv
import lzma
import math
import re
import struct
import sys
import tempfile
import time
import zlib
from bisect import bisect_right
from collections import defaultdict
from pathlib import Path

import numpy as np

MAGIC_RAW = b"VNR2"
MAGIC_EC = b"VNR3"
FIXED = struct.Struct("<BBHHHHf")  # arch, bits, hidden width, frames, height, width_px, w0
ARCH_SIREN3 = 1
N_TENSORS = 8

PREC = 48
TOP = 1 << PREC
HALF = TOP >> 1
QUARTER = TOP >> 2
FREQ_BITS = 24
FREQ_TOTAL = 1 << FREQ_BITS

CSV_FIELDS = [
    "file", "width", "bits", "seed", "learning_rate", "params", "frames", "height",
    "width_px", "raw_bytes", "ec_bytes", "saving_pct", "bpp_raw", "bpp_ec",
    "empirical_entropy_bytes", "empirical_saving_pct", "lzma_bytes", "zlib_bytes",
    "modeled_tensors", "encode_seconds", "decode_seconds", "lossless",
    "psnr_db", "psnr_mean_frame_db",
]


def tensor_layout(width: int) -> list[tuple[str, tuple[int, ...]]]:
    return [
        ("l1.weight", (width, 3)), ("l1.bias", (width,)),
        ("l2.weight", (width, width)), ("l2.bias", (width,)),
        ("l3.weight", (width, width)), ("l3.bias", (width,)),
        ("out.weight", (3, width)), ("out.bias", (3,)),
    ]


# ---------------------------------------------------------------- VNR2 parsing
def pack_symbols(q: np.ndarray, bits: int) -> bytes:
    bit_values = ((q[:, None].astype(np.uint32) >> np.arange(bits - 1, -1, -1)) & 1).astype(np.uint8)
    return np.packbits(bit_values.ravel()).tobytes()


def unpack_symbols(data: bytes, count: int, bits: int) -> np.ndarray:
    if len(data) != (count * bits + 7) // 8:
        raise ValueError("Invalid tensor payload length")
    binary = np.unpackbits(np.frombuffer(data, dtype=np.uint8))[: count * bits].reshape(count, bits)
    return (binary.astype(np.uint32) << np.arange(bits - 1, -1, -1, dtype=np.uint32)).sum(axis=1)


def parse_fixed(raw: bytes, magic: bytes) -> tuple[dict, int]:
    if raw[:4] != magic:
        raise ValueError(f"Not a {magic.decode()} stream")
    fixed_end = 4 + FIXED.size
    if len(raw) < fixed_end + 8 * N_TENSORS:
        raise ValueError("Truncated header")
    arch, bits, hidden, frames, height, width_px, w0 = FIXED.unpack_from(raw, 4)
    if arch != ARCH_SIREN3 or not 1 <= bits <= 16 or min(hidden, frames, height, width_px) < 1:
        raise ValueError("Unsupported or invalid header")
    meta = {"bits": bits, "hidden": hidden, "frames": frames, "height": height,
            "width_px": width_px, "w0": w0}
    lohi = [struct.unpack_from("<ff", raw, fixed_end + 8 * i) for i in range(N_TENSORS)]
    meta["lohi"] = lohi
    return meta, fixed_end + 8 * N_TENSORS


def parse_vnr2(raw: bytes) -> dict:
    meta, pos = parse_fixed(raw, MAGIC_RAW)
    bits = meta["bits"]
    tensors = []
    for (name, shape), (lo, hi) in zip(tensor_layout(meta["hidden"]), meta["lohi"]):
        count = int(np.prod(shape))
        size = (count * bits + 7) // 8
        if pos + size > len(raw):
            raise ValueError(f"Truncated payload for {name}")
        tensors.append((name, shape, lo, hi, unpack_symbols(raw[pos:pos + size], count, bits)))
        pos += size
    if pos != len(raw):
        raise ValueError("Trailing bytes after the last tensor")
    meta["tensors"] = tensors
    meta["header_bytes"] = 4 + FIXED.size + 8 * N_TENSORS
    return meta


def fixed_bytes(meta: dict, magic: bytes) -> bytes:
    blob = magic + FIXED.pack(ARCH_SIREN3, meta["bits"], meta["hidden"], meta["frames"],
                              meta["height"], meta["width_px"], meta["w0"])
    for lo, hi in meta["lohi"]:
        blob += struct.pack("<ff", lo, hi)
    return blob


def build_vnr2(meta: dict, tensors: list) -> bytes:
    blob = fixed_bytes(meta, MAGIC_RAW)
    return blob + b"".join(pack_symbols(q, meta["bits"]) for *_, q in tensors)


# --------------------------------------------------------------- probability model
def laplace_pmf(bits: int, lo: float, hi: float, scale: float) -> np.ndarray:
    levels = (1 << bits) - 1
    step = (hi - lo) / levels
    z = (lo + (np.arange(levels) + 0.5) * step) / scale  # edges between bins q and q+1
    cdf = np.where(z < 0, 0.5 * np.exp(np.minimum(z, 0.0)), 1 - 0.5 * np.exp(-np.maximum(z, 0.0)))
    return np.diff(np.concatenate(([0.0], cdf, [1.0])))  # outer bins absorb the tails


def freq_table(pmf: np.ndarray) -> tuple[list[int], np.ndarray]:
    k = len(pmf)
    freq = np.floor(np.maximum(pmf, 0.0) * (FREQ_TOTAL - k)).astype(np.int64) + 1
    freq[int(np.argmax(freq))] += FREQ_TOTAL - int(freq.sum())
    if freq.min() < 1 or int(freq.sum()) != FREQ_TOTAL:
        raise RuntimeError("Invalid frequency table")
    return [0] + np.cumsum(freq).tolist(), freq


def tensor_model(bits: int, lo: float, hi: float, scale16: np.float16):
    return freq_table(laplace_pmf(bits, lo, hi, float(scale16)))


# --------------------------------------------------------------- arithmetic coder
def ac_encode(plan: list) -> bytes:
    """plan: list of (symbols, cum or None, bits); cum None means uniform over 2^bits."""
    low, high, pending = 0, TOP - 1, 0
    out: list[int] = []
    for q, cum, bits in plan:
        total = FREQ_TOTAL if cum is not None else (1 << bits)
        for s in q.tolist():
            c_lo, c_hi = (cum[s], cum[s + 1]) if cum is not None else (s, s + 1)
            rng = high - low + 1
            high = low + rng * c_hi // total - 1
            low = low + rng * c_lo // total
            while True:
                if high < HALF:
                    out.append(0)
                    if pending:
                        out.extend([1] * pending)
                        pending = 0
                elif low >= HALF:
                    out.append(1)
                    if pending:
                        out.extend([0] * pending)
                        pending = 0
                    low -= HALF
                    high -= HALF
                elif low >= QUARTER and high < 3 * QUARTER:
                    pending += 1
                    low -= QUARTER
                    high -= QUARTER
                else:
                    break
                low <<= 1
                high = (high << 1) | 1
    pending += 1
    if low < QUARTER:
        out.append(0)
        out.extend([1] * pending)
    else:
        out.append(1)
        out.extend([0] * pending)
    return np.packbits(np.array(out, dtype=np.uint8)).tobytes()


def ac_decode(data: bytes, plan: list) -> list[np.ndarray]:
    """plan: list of (count, cum or None, bits). Returns one symbol array per tensor."""
    stream = np.unpackbits(np.frombuffer(data, dtype=np.uint8)).tolist()
    n_stream = len(stream)
    pos = 0
    value = 0
    for _ in range(PREC):
        value = (value << 1) | (stream[pos] if pos < n_stream else 0)
        pos += 1
    low, high = 0, TOP - 1
    result = []
    for count, cum, bits in plan:
        total = FREQ_TOTAL if cum is not None else (1 << bits)
        symbols = np.empty(count, dtype=np.uint32)
        for i in range(count):
            rng = high - low + 1
            scaled = ((value - low + 1) * total - 1) // rng
            s = bisect_right(cum, scaled) - 1 if cum is not None else scaled
            c_lo, c_hi = (cum[s], cum[s + 1]) if cum is not None else (s, s + 1)
            high = low + rng * c_hi // total - 1
            low = low + rng * c_lo // total
            while True:
                if high < HALF:
                    pass
                elif low >= HALF:
                    value -= HALF
                    low -= HALF
                    high -= HALF
                elif low >= QUARTER and high < 3 * QUARTER:
                    value -= QUARTER
                    low -= QUARTER
                    high -= QUARTER
                else:
                    break
                low <<= 1
                high = (high << 1) | 1
                value = (value << 1) | (stream[pos] if pos < n_stream else 0)
                pos += 1
            symbols[i] = s
        result.append(symbols)
    return result


# --------------------------------------------------------------- VNR3 container
def encode_vnc(meta: dict) -> tuple[bytes, int]:
    bits = meta["bits"]
    levels = (1 << bits) - 1
    plan, scales, mask = [], [], 0
    for i, (_, _, lo, hi, q) in enumerate(meta["tensors"]):
        chosen = None
        if q.size >= 2 and hi > lo:
            values = lo + q.astype(np.float64) * (hi - lo) / levels
            scale16 = np.float16(np.mean(np.abs(values)))
            if np.isfinite(scale16) and scale16 > 0:
                cum, freq = tensor_model(bits, lo, hi, scale16)
                cost = float(-np.log2(freq[q] / FREQ_TOTAL).sum()) + 16  # + the float16 scale
                if cost < q.size * bits:
                    chosen = (scale16, cum)
        if chosen is None:
            plan.append((q, None, bits))
        else:
            mask |= 1 << i
            scales.append(chosen[0])
            plan.append((q, chosen[1], bits))
    blob = fixed_bytes(meta, MAGIC_EC) + bytes([mask])
    blob += b"".join(struct.pack("<e", float(s)) for s in scales)
    return blob + ac_encode(plan), bin(mask).count("1")


def decode_vnc(raw: bytes) -> dict:
    meta, pos = parse_fixed(raw, MAGIC_EC)
    bits = meta["bits"]
    mask = raw[pos]
    pos += 1
    layout = tensor_layout(meta["hidden"])
    plan = []
    for i, ((_, shape), (lo, hi)) in enumerate(zip(layout, meta["lohi"])):
        count = int(np.prod(shape))
        if mask >> i & 1:
            scale16 = np.float16(struct.unpack_from("<e", raw, pos)[0])
            pos += 2
            plan.append((count, tensor_model(bits, lo, hi, scale16)[0], bits))
        else:
            plan.append((count, None, bits))
    decoded = ac_decode(raw[pos:], plan)
    meta["tensors"] = [
        (name, shape, lo, hi, q)
        for (name, shape), (lo, hi), q in zip(layout, meta["lohi"], decoded)
    ]
    return meta


# --------------------------------------------------------------- analysis helpers
def empirical_entropy_bytes(meta: dict) -> float:
    total = 0.0
    for *_, q in meta["tensors"]:
        p = np.bincount(q)
        p = p[p > 0] / q.size
        total += -(p * np.log2(p)).sum() * q.size
    return total / 8


NAME = re.compile(r"w(\d+)_b(\d+)_lr([0-9._e+-]+?)_s(\d+)")


def parse_name(path: Path) -> tuple:
    m = NAME.search(path.stem)
    if not m:
        return None, None, None, None
    return int(m[1]), int(m[2]), float(m[3].replace("_", ".")), int(m[4])


def load_psnr(csv_path: Path | None) -> list[dict]:
    if csv_path is None:
        return []
    with csv_path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def find_psnr(rows: list[dict], width, bits, lr, seed) -> tuple[str, str]:
    for row in rows:
        try:
            if (int(row["width"]) == width and int(row["bits"]) == bits and int(row["seed"]) == seed
                    and math.isclose(float(row["learning_rate"]), lr, rel_tol=1e-6)):
                return row["psnr_db"], row["psnr_mean_frame_db"]
        except (KeyError, ValueError):
            continue
    return "", ""


def process(path: Path, vnc_dir: Path | None, psnr_rows: list[dict]) -> dict:
    raw = path.read_bytes()
    meta = parse_vnr2(raw)
    t0 = time.perf_counter()
    blob, modeled = encode_vnc(meta)
    encode_seconds = time.perf_counter() - t0
    t0 = time.perf_counter()
    decoded = decode_vnc(blob)
    decode_seconds = time.perf_counter() - t0
    rebuilt = build_vnr2(decoded, decoded["tensors"])
    lossless = rebuilt == raw
    if vnc_dir is not None:
        vnc_dir.mkdir(parents=True, exist_ok=True)
        (vnc_dir / (path.stem + ".vnc")).write_bytes(blob)
    width, bits, lr, seed = parse_name(path)
    pixels = meta["frames"] * meta["height"] * meta["width_px"]
    bound = empirical_entropy_bytes(meta) + meta["header_bytes"]
    psnr = find_psnr(psnr_rows, meta["hidden"], meta["bits"], lr, seed) if lr is not None else ("", "")
    return {
        "file": path.name, "width": meta["hidden"], "bits": meta["bits"], "seed": seed if seed is not None else "",
        "learning_rate": f"{lr:g}" if lr is not None else "",
        "params": sum(q.size for *_, q in meta["tensors"]), "frames": meta["frames"],
        "height": meta["height"], "width_px": meta["width_px"],
        "raw_bytes": len(raw), "ec_bytes": len(blob),
        "saving_pct": f"{100 * (1 - len(blob) / len(raw)):.2f}",
        "bpp_raw": f"{8 * len(raw) / pixels:.9f}", "bpp_ec": f"{8 * len(blob) / pixels:.9f}",
        "empirical_entropy_bytes": f"{bound:.1f}",
        "empirical_saving_pct": f"{100 * (1 - bound / len(raw)):.2f}",
        "lzma_bytes": len(lzma.compress(raw, preset=9 | lzma.PRESET_EXTREME)),
        "zlib_bytes": len(zlib.compress(raw, 9)),
        "modeled_tensors": modeled, "encode_seconds": f"{encode_seconds:.4f}",
        "decode_seconds": f"{decode_seconds:.4f}", "lossless": lossless,
        "psnr_db": psnr[0], "psnr_mean_frame_db": psnr[1],
    }


def summarize(rows: list[dict]) -> str:
    groups = defaultdict(list)
    for r in rows:
        groups[(int(r["width"]), int(r["bits"]))].append(r)
    lines = [
        "width bits  n   raw_B    ec_B  saving%  entropy-bound%  lzma_B  all_lossless",
    ]
    for (width, bits), items in sorted(groups.items()):
        mean = lambda key: sum(float(i[key]) for i in items) / len(items)
        lines.append(
            f"{width:5d} {bits:4d} {len(items):3d} {mean('raw_bytes'):8.0f} {mean('ec_bytes'):7.0f} "
            f"{mean('saving_pct'):8.1f} {mean('empirical_saving_pct'):14.1f} {mean('lzma_bytes'):7.0f}  "
            f"{all(i['lossless'] for i in items)}"
        )
    lines.append("")
    lines.append("entropy-bound% excludes the cost of transmitting the model, so no coder reaches it. It is only")
    lines.append("meaningful when a tensor has many more symbols than the alphabet (2^bits); at 10-12 bits on")
    lines.append("small widths it is optimistic, so compare ec_B with raw_B, not with the bound.")
    lines.append("lzma_B is a generic compressor on the whole raw file, for reference.")
    return "\n".join(lines)


def collect(inputs: list[Path]) -> list[Path]:
    files = []
    for item in inputs:
        files.extend(sorted(item.glob("*.vnr")) if item.is_dir() else [item])
    return files


def decode_to_video(vnc: Path, output: Path) -> None:
    meta = decode_vnc(vnc.read_bytes())
    raw = build_vnr2(meta, meta["tensors"])
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from video_codec import decode_file  # needs torch; imported only for --decode

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp) / "rebuilt.vnr"
        tmp_path.write_bytes(raw)
        decode_file(tmp_path, output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("inputs", nargs="*", type=Path, help=".vnr files or folders containing them")
    parser.add_argument("--out", type=Path, default=Path("entropy_results"))
    parser.add_argument("--results-csv", type=Path, help="video_codec results.csv to attach PSNR from")
    parser.add_argument("--no-write", action="store_true", help="do not write the .vnc files")
    parser.add_argument("--decode", type=Path, help="decode one .vnc file to a video array")
    parser.add_argument("--decoded-out", type=Path, default=Path("decoded_video.npy"))
    args = parser.parse_args()

    if args.decode:
        decode_to_video(args.decode, args.decoded_out)
        return
    files = collect(args.inputs)
    if not files:
        parser.error("give at least one .vnr file or a folder containing .vnr files")
    psnr_rows = load_psnr(args.results_csv)
    args.out.mkdir(parents=True, exist_ok=True)
    vnc_dir = None if args.no_write else args.out / "vnc"
    rows = []
    for path in files:
        try:
            row = process(path, vnc_dir, psnr_rows)
        except ValueError as error:
            print(f"skipping {path.name}: {error}")
            continue
        rows.append(row)
        print(f"{row['file']}: {row['raw_bytes']} -> {row['ec_bytes']} bytes "
              f"({row['saving_pct']}% smaller), lossless={row['lossless']}", flush=True)
    if not rows:
        sys.exit("no usable VNR2 files found (VNR1 files with the JSON header are not supported)")
    with (args.out / "results.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    summary = summarize(rows)
    (args.out / "summary.txt").write_text(summary + "\n", encoding="utf-8")
    print("\n" + summary)
    if not all(r["lossless"] for r in rows):
        sys.exit("ERROR: at least one file did not round-trip losslessly")


if __name__ == "__main__":
    main()
