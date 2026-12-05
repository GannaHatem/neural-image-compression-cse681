# M3 HoneyBee coordinate video codec

This script fits a SIREN coordinate network to the same Bee RGB reference used
by the x265 baseline:

`Milestone 3/videoBaseline/video_baseline_results/ref_rgb.npy`

The reference is 30 RGB frames of size 180x240. Its saved protocol records the
crop at `(x=580, y=450)`. Use this `.npy` file directly; do not regenerate it
with the baseline script's different default crop.

## Model and training protocol

- Input coordinates are `(x, y, t)`, each linearly normalized to `[-1, 1]`.
- The network has three width-`W` sine hidden layers and a linear three-channel
  RGB output. SIREN initialization and `w0=30` match the project's M2 SIREN.
- RGB targets are divided by 255. Training minimizes sampled-pixel RGB MSE
  with Adam, default learning rate `0.001`, batch size `2048`, and seed `42`.
- Defaults are 5,000 steps, CPU, and widths `32, 64, 128`. Keep steps,
  learning rate, batch size, seed, and thread count fixed across widths.

## Smoke test

From the repository root, this short run checks training, weight quantization,
bitstream loading, and the standalone decoder. Its quality is only a pipeline
check, not a result for the report.

```powershell
python "Milestone 3\videoCodec\video_codec.py" --widths 8 --bits 8 --steps 2 --batch 32 --threads 1 --out "Milestone 3\videoCodec\smoke"
python "Milestone 3\videoCodec\video_codec.py" --decode "Milestone 3\videoCodec\smoke\width8_8bit.vnr" --decoded-out "Milestone 3\videoCodec\smoke\decoded.npy"
```

The standalone decode command only needs the `.vnr` file and this script; it
does not load the reference or training checkpoint.

## Full width and precision sweep

```powershell
python "Milestone 3\videoCodec\video_codec.py" --widths 32 64 128 --bits 6 8 10 --steps 5000 --batch 2048 --learning-rate 0.001 --seed 42 --threads 4 --out "Milestone 3\videoCodec\video_codec_results"
```

Each width is trained once; its fitted weights are encoded at each requested
precision. The output directory contains:

- `config.json`: reference, model, and training settings.
- `width{W}_{B}bit.vnr`: self-contained quantized bitstreams, where `W` is
  network width and `B` is weight precision.
- `results.csv`: timing, file size, bpp, and decoded quality for each width and
  precision.

The bitstream stores model metadata (including dimensions and frame rate) and
per-tensor min/max values followed by bit-packed, uniformly quantized weights.
The decoder reconstructs the model and all RGB frames from those bytes.

## Measurement protocol

- **Rate:** `8 * bitstream_bytes / (frames * height * width)`. The byte count
  includes the bitstream header and padding.
- **Quality:** round the decoded output to 8-bit RGB, then compute PSNR from
  MSE over all frames, pixels, and RGB channels. `psnr_mean_frame_db` is also
  reported for comparison with the x265 baseline.
- **Timing:** `training_seconds` is the network fitting wall time;
  `encode_seconds` is bitstream serialization time; `decode_seconds` includes
  loading the bitstream and reconstructing the full patch.

The x265 baseline's `psnr_db` uses the same all-frame RGB MSE definition, and
its bpp uses the same spatial-temporal denominator.
