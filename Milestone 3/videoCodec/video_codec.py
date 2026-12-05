#!/usr/bin/env python3
"""Fit, encode, and independently decode a quantized SIREN for the HoneyBee patch.

Quick round-trip smoke test:
  python video_codec.py --widths 8 --bits 8 --steps 2 --batch 32 --threads 1 --out smoke
  python video_codec.py --decode smoke/width8_8bit.vnr --decoded-out smoke/decoded.npy

Full CPU sweep:
  python video_codec.py --widths 32 64 128 --bits 6 8 10 --steps 5000 --seed 42 \
      --threads 4 --out video_codec_results
"""
import argparse
import csv
import json
import math
import struct
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn


HERE = Path(__file__).resolve().parent
DEFAULT_REFERENCE = (
    HERE.parent / "videoBaseline" / "video_baseline_results" / "ref_rgb.npy"
)
MAGIC = b"VNR1"
COORDINATE_CONVENTION = "x,y,t normalized to [-1,1]"
W0 = 30.0
CSV_FIELDS = [
    "width", "bits", "steps", "seed", "training_seconds", "encode_seconds",
    "decode_seconds", "file_bytes", "bpp", "psnr_db", "psnr_mean_frame_db",
]


class VideoSiren(nn.Module):
    def __init__(self, width: int, w0: float = W0):
        super().__init__()
        self.w0 = w0
        self.l1 = nn.Linear(3, width)
        self.l2 = nn.Linear(width, width)
        self.l3 = nn.Linear(width, width)
        self.out = nn.Linear(width, 3)
        with torch.no_grad():
            self.l1.weight.uniform_(-1.0 / 3, 1.0 / 3)
            for layer in (self.l2, self.l3, self.out):
                bound = math.sqrt(6.0 / layer.in_features) / w0
                layer.weight.uniform_(-bound, bound)

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        x = torch.sin(self.w0 * self.l1(coords))
        x = torch.sin(self.w0 * self.l2(x))
        x = torch.sin(self.w0 * self.l3(x))
        return self.out(x) + 0.5


def coordinates(indices: torch.Tensor, width: int, height: int, frames: int) -> torch.Tensor:
    frame_size = width * height
    t = torch.div(indices, frame_size, rounding_mode="floor")
    within_frame = indices.remainder(frame_size)
    x = within_frame.remainder(width)
    y = torch.div(within_frame, width, rounding_mode="floor")
    return torch.stack(
        (
            x.float() / max(width - 1, 1) * 2 - 1,
            y.float() / max(height - 1, 1) * 2 - 1,
            t.float() / max(frames - 1, 1) * 2 - 1,
        ),
        dim=1,
    )


def reconstruct(model: VideoSiren, width: int, height: int, frames: int) -> np.ndarray:
    total = width * height * frames
    out = np.empty((total, 3), dtype=np.uint8)
    device = next(model.parameters()).device
    with torch.inference_mode():
        for start in range(0, total, 8192):
            end = min(start + 8192, total)
            idx = torch.arange(start, end, device=device)
            rgb = model(coordinates(idx, width, height, frames))
            out[start:end] = np.clip(
                np.rint(rgb.cpu().numpy() * 255), 0, 255
            ).astype(np.uint8)
    return out.reshape(frames, height, width, 3)


def psnr(reference: np.ndarray, decoded: np.ndarray) -> tuple[float, float]:
    error = (decoded.astype(np.float64) - reference.astype(np.float64)) ** 2
    mse = float(error.mean())
    volume_psnr = float("inf") if mse == 0 else 10 * math.log10(255**2 / mse)
    frame_mse = error.mean(axis=(1, 2, 3))
    frame_psnr = np.where(frame_mse == 0, np.inf, 10 * np.log10(255**2 / frame_mse))
    return volume_psnr, float(frame_psnr.mean())


def pack_tensor(values: np.ndarray, bits: int) -> tuple[float, float, bytes]:
    values = np.asarray(values, dtype=np.float32)
    lo, hi = float(values.min()), float(values.max())
    if hi == lo:
        q = np.zeros(values.size, dtype=np.uint16)
    else:
        levels = (1 << bits) - 1
        q = np.rint(
            (values.astype(np.float64).ravel() - lo) / (hi - lo) * levels
        ).astype(np.uint16)
    bit_values = (
        (q[:, None] >> np.arange(bits - 1, -1, -1)) & 1
    ).astype(np.uint8)
    return lo, hi, np.packbits(bit_values.ravel()).tobytes()


def unpack_tensor(data: bytes, count: int, bits: int, lo: float, hi: float) -> np.ndarray:
    expected_bytes = (count * bits + 7) // 8
    if len(data) != expected_bytes:
        raise ValueError("Invalid tensor payload length")
    binary = np.unpackbits(np.frombuffer(data, dtype=np.uint8))[: count * bits]
    binary = binary.reshape(count, bits)
    shifts = np.arange(bits - 1, -1, -1, dtype=np.uint32)
    q = (binary.astype(np.uint32) << shifts).sum(axis=1)
    return lo + q.astype(np.float64) / ((1 << bits) - 1) * (hi - lo)


def write_bitstream(
    model: VideoSiren,
    path: Path,
    frames: int,
    height: int,
    width: int,
    fps: int,
    bits: int,
    seed: int,
    steps: int,
) -> None:
    header = {
        "version": 1,
        "architecture": "siren-3-hidden-layers",
        "width": model.l1.out_features,
        "w0": model.w0,
        "frames": frames,
        "height": height,
        "width_pixels": width,
        "fps": fps,
        "bits": bits,
        "seed": seed,
        "steps": steps,
        "coordinate_convention": COORDINATE_CONVENTION,
        "tensors": [],
    }
    payload = bytearray()
    for name, parameter in model.named_parameters():
        lo, hi, packed = pack_tensor(parameter.detach().cpu().numpy(), bits)
        header["tensors"].append(
            {
                "name": name,
                "shape": list(parameter.shape),
                "lo": lo,
                "hi": hi,
                "bytes": len(packed),
            }
        )
        payload.extend(packed)
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.write_bytes(MAGIC + struct.pack("<I", len(header_bytes)) + header_bytes + payload)


def read_bitstream(path: Path) -> tuple[VideoSiren, dict]:
    raw = path.read_bytes()
    if len(raw) < 8 or raw[:4] != MAGIC:
        raise ValueError("Not a VNR1 video bitstream")
    header_size = struct.unpack("<I", raw[4:8])[0]
    payload_start = 8 + header_size
    if payload_start > len(raw):
        raise ValueError("Truncated bitstream header")
    meta = json.loads(raw[8:payload_start])
    if (
        meta.get("version") != 1
        or meta.get("architecture") != "siren-3-hidden-layers"
        or meta.get("coordinate_convention") != COORDINATE_CONVENTION
    ):
        raise ValueError("Unsupported bitstream metadata")
    bits = int(meta["bits"])
    if not 1 <= bits <= 16:
        raise ValueError("Unsupported weight precision")

    model = VideoSiren(int(meta["width"]), float(meta["w0"]))
    parameters = dict(model.named_parameters())
    pos = payload_start
    seen = set()
    with torch.no_grad():
        for tensor in meta["tensors"]:
            name = tensor["name"]
            if name not in parameters or name in seen:
                raise ValueError(f"Unexpected or duplicate tensor: {name}")
            parameter = parameters[name]
            shape = tuple(int(dimension) for dimension in tensor["shape"])
            if shape != tuple(parameter.shape):
                raise ValueError(f"Tensor shape mismatch for {name}")
            size = int(tensor["bytes"])
            if size < 0 or pos + size > len(raw):
                raise ValueError(f"Truncated tensor payload for {name}")
            count = int(np.prod(shape))
            values = unpack_tensor(raw[pos : pos + size], count, bits, float(tensor["lo"]), float(tensor["hi"]))
            parameter.copy_(torch.from_numpy(values.reshape(shape).astype(np.float32)))
            pos += size
            seen.add(name)
    if seen != set(parameters) or pos != len(raw):
        raise ValueError("Bitstream tensor list or payload length is invalid")
    return model.eval(), meta


def load_reference(path: Path) -> np.ndarray:
    reference = np.load(path)
    if reference.dtype != np.uint8 or reference.ndim != 4 or reference.shape[-1] != 3:
        raise ValueError("Reference must be uint8 RGB with shape (T,H,W,3)")
    return reference


def read_protocol(reference_path: Path) -> dict:
    protocol = reference_path.parent / "protocol.json"
    if protocol.exists():
        return json.loads(protocol.read_text(encoding="utf-8"))
    return {"fps": 120}


def train(args: argparse.Namespace) -> None:
    reference = load_reference(args.reference)
    frames, height, width, _ = reference.shape
    pixels = torch.from_numpy(reference.copy()).float().reshape(-1, 3) / 255.0
    args.out.mkdir(parents=True, exist_ok=True)
    config = {
        "reference": str(args.reference.resolve()),
        "reference_shape": list(reference.shape),
        "architecture": "SIREN, 3 hidden layers, sine activation, linear RGB output",
        "w0": W0,
        "coordinate_convention": COORDINATE_CONVENTION,
        "optimizer": "Adam",
        "learning_rate": args.learning_rate,
        "steps": args.steps,
        "batch_size": args.batch,
        "seed": args.seed,
        "widths": args.widths,
        "bits": args.bits,
        "torch": torch.__version__,
        "threads": args.threads,
        "device": "cpu",
        "psnr": "RGB uint8; volume MSE over all frames, pixels, and channels",
    }
    protocol = read_protocol(args.reference)
    fps = int(protocol["fps"])
    config["reference_protocol"] = protocol
    (args.out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    rows = []

    for width_sweep in args.widths:
        torch.manual_seed(args.seed)
        model = VideoSiren(width_sweep)
        optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
        start = time.perf_counter()
        for step in range(1, args.steps + 1):
            indices = torch.randint(0, pixels.shape[0], (args.batch,))
            predicted = model(coordinates(indices, width, height, frames))
            loss = (predicted - pixels[indices]).square().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            if step == 1 or step % args.log_every == 0 or step == args.steps:
                print(
                    f"width={width_sweep} step={step}/{args.steps} "
                    f"batch_mse={loss.item():.6f} elapsed={time.perf_counter() - start:.1f}s",
                    flush=True,
                )
        training_seconds = time.perf_counter() - start

        for bits in args.bits:
            bitstream = args.out / f"width{width_sweep}_{bits}bit.vnr"
            encode_start = time.perf_counter()
            write_bitstream(model, bitstream, frames, height, width, fps, bits, args.seed, args.steps)
            encode_seconds = time.perf_counter() - encode_start

            decode_start = time.perf_counter()
            decoded_model, meta = read_bitstream(bitstream)
            decoded = reconstruct(
                decoded_model, int(meta["width_pixels"]), int(meta["height"]), int(meta["frames"])
            )
            decode_seconds = time.perf_counter() - decode_start
            volume_psnr, mean_frame_psnr = psnr(reference, decoded)
            file_bytes = bitstream.stat().st_size
            row = {
                "width": width_sweep,
                "bits": bits,
                "steps": args.steps,
                "seed": args.seed,
                "training_seconds": f"{training_seconds:.6f}",
                "encode_seconds": f"{encode_seconds:.6f}",
                "decode_seconds": f"{decode_seconds:.6f}",
                "file_bytes": file_bytes,
                "bpp": f"{8 * file_bytes / (frames * height * width):.9f}",
                "psnr_db": f"{volume_psnr:.6f}",
                "psnr_mean_frame_db": f"{mean_frame_psnr:.6f}",
            }
            rows.append(row)
            print(row, flush=True)

    with (args.out / "results.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def decode_file(bitstream: Path, output: Path) -> None:
    model, meta = read_bitstream(bitstream)
    decoded = reconstruct(
        model, int(meta["width_pixels"]), int(meta["height"]), int(meta["frames"])
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    np.save(output, decoded)
    print(f"decoded {decoded.shape} RGB frames to {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--out", type=Path, default=HERE / "video_codec_results")
    parser.add_argument("--widths", type=int, nargs="+", default=[32, 64, 128])
    parser.add_argument("--bits", type=int, nargs="+", default=[8])
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--batch", type=int, default=2048)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--log-every", type=int, default=500)
    parser.add_argument("--decode", type=Path, help="decode one .vnr file without the source video")
    parser.add_argument("--decoded-out", type=Path, default=Path("decoded_video.npy"))
    args = parser.parse_args()

    if args.decode:
        decode_file(args.decode, args.decoded_out)
        return
    if (
        not args.widths
        or any(width < 1 for width in args.widths)
        or not args.bits
        or any(bits < 1 or bits > 16 for bits in args.bits)
        or args.steps < 1
        or args.batch < 1
        or args.learning_rate <= 0
        or args.threads < 1
        or args.log_every < 1
    ):
        parser.error("widths, bits, steps, batch, learning rate, threads, and log interval must be positive")
    torch.set_num_threads(args.threads)
    train(args)


if __name__ == "__main__":
    main()
