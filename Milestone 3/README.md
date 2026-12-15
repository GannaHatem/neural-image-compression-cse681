# Milestone 3

This branch (`m3_Nour`) evaluates an overfit implicit neural codec. It uses
Fourier-feature MLPs on all 24 Kodak images and SIREN/Fourier MLPs on 30
frames of a UVG HoneyBee patch, 240x180 at `(x=580, y=450)`.

## Folder map

- `PROTOCOL.md`: frozen evaluation rules and amendments.
- `videoBaseline/`: UVG crop, x265 baselines, and frozen references.
- `videoCodec/`: SIREN training, tuning/budget runs, `.vnr` files, entropy coding,
  and timing data.
- `videoFourier/`: Fourier-feature video MLP and tables.
- `image_entropy/`: compact 82-byte image streams and entropy-coding results.
- `JPEG_Finer/`: extra JPEG grids and comparison scripts.
- `matched_images/`, `matched_video/`: matched-rate CSV tables.
- `figures/`: RD plots and committed summary tables.
- `kodak_dataset/`: local Kodak PNG dataset (not in git).
- `HoneyBee.yuv`: local raw UVG YUV source (not in git).
- `reruns/`: new output root for every reproducible rerun.

## Setup

Recorded environment:

- Python 3.11.9
- PyTorch 2.7.1 on CPU
- NumPy 2.4.4
- Pillow 12.2.0
- Matplotlib 3.10.9
- FFmpeg 9.1 with libx265 4.3

Python imports: `torch`, `numpy`, `PIL`, `matplotlib`; scripts also use the
Python standard library. Install with:

```powershell
python -m pip install -r "Milestone 3\requirements.txt"
```

FFmpeg must be on `PATH`, or passed with `--ffmpeg`.

## Data

- Kodak: 24 PNG files from the
  [Kodak Lossless True Color Image Suite](http://r0k.us/graphics/kodak/),
  placed in `Milestone 3\kodak_dataset\kodim01.png` through `kodim24.png`.
- UVG HoneyBee: raw 1920x1080, 8-bit 4:2:0 YUV source from the
  [UVG Dataset](https://ultravideo.fi/dataset.html).
- UVG licence: CC BY-NC 4.0.
- `Milestone 3\kodak_dataset\kodim*.png` and `Milestone 3\HoneyBee.yuv` are not
  in git.

## Commands

Run all commands from the repository root. Every rerun command below writes
under `reruns\`; do not write into `results_final`, other frozen result folders,
or committed `Milestone 2\results_m3_images_*` folders.

### 1. Video baseline

SEI-included and no-SEI baselines both use crop x=580, y=450. The baseline
scripts default to x=840, so always pass both crop options.

```powershell
python "Milestone 3\videoBaseline\videoBaseline.py" --yuv "Milestone 3\HoneyBee.yuv" --out "reruns\videoBaseline\sei_full" --crop-x 580 --crop-y 450 --frames 30 --width 240 --height 180 --fps 120 --crfs 10 12 14 16 18 20 25 27 28 30 32 33 35 40 45 51
python "Milestone 3\videoBaseline\videoBaseline.py" --yuv "Milestone 3\HoneyBee.yuv" --out "reruns\videoBaseline\sei_extra" --crop-x 580 --crop-y 450 --frames 30 --width 240 --height 180 --fps 120 --crfs 37 38
python "Milestone 3\videoBaseline\videoBaseline_noinfo.py" --yuv "Milestone 3\HoneyBee.yuv" --out "reruns\videoBaseline\nosei_full" --crop-x 580 --crop-y 450 --frames 30 --width 240 --height 180 --fps 120 --crfs 10 12 14 16 18 20 25 27 28 30 32 33 35 40 45 51
python "Milestone 3\videoBaseline\videoBaseline_noinfo.py" --yuv "Milestone 3\HoneyBee.yuv" --out "reruns\videoBaseline\nosei_extra" --crop-x 580 --crop-y 450 --frames 30 --width 240 --height 180 --fps 120 --crfs 37 38
```

Baseline CSV outputs: `reruns\videoBaseline\sei_full\x265_results.csv` and
`reruns\videoBaseline\nosei_full\x265_results.csv`.

### 2. Image Fourier refits and HEVC

The refits use unchanged `Milestone 2\m2_codec.py` on the i7-1165G7.

```powershell
python "Milestone 2\m2_codec.py" --dataset "Milestone 3\kodak_dataset" --images 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 --widths 64 --bits 6 8 10 --steps 5000 --batch 2048 --threads 4 --out "reruns\image_m3_w64"
python "Milestone 2\m2_codec.py" --dataset "Milestone 3\kodak_dataset" --images 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 --widths 32 128 --bits 6 8 10 --steps 5000 --batch 2048 --threads 4 --out "reruns\image_m3_w32_w128"
python "Milestone 2\hevc_m2.py" --dataset "Milestone 3\kodak_dataset" --out "reruns\image_hevc_sei" --crf 10 20 30 40 45 51
python "Milestone 2\hevc_m2_noinfo.py" --dataset "Milestone 3\kodak_dataset" --out "reruns\image_hevc_nosei" --crf 10 20 30 40 45 51
```

The HEVC aggregate CSV paths are `reruns\image_hevc_sei\hevc_all.csv` and
`reruns\image_hevc_nosei\hevc_all.csv`. The existing committed with-SEI CSV is
`Milestone 2\hevc_all.csv`; `results_hevc_m2` does not exist. The existing
no-SEI CSV is `Milestone 2\results_hevc_m2_noinfo\hevc_all.csv`.

### 3. SIREN video

Final sweep:

```powershell
python "Milestone 3\videoCodec\video_codec.py" --reference "Milestone 3\videoBaseline\video_baseline_results\ref_rgb.npy" --widths 32 64 --bits 6 8 10 12 --learning-rates 0.001 --seeds 42 43 44 --steps 5000 --batch 2048 --threads 4 --header compact --out "reruns\video_siren_w32_w64"
python "Milestone 3\videoCodec\video_codec.py" --reference "Milestone 3\videoBaseline\video_baseline_results\ref_rgb.npy" --widths 128 --bits 6 8 10 12 --learning-rates 0.0001 --seeds 42 43 44 --steps 5000 --batch 2048 --threads 4 --header compact --out "reruns\video_siren_w128"

Import-Csv "reruns\video_siren_w32_w64\results.csv","reruns\video_siren_w128\results.csv" |
  Export-Csv "reruns\video_siren_final\video_final_results.csv" -NoTypeInformation
```

`video_codec.py` does not write `video_final_results.csv`; the PowerShell import
step creates it from both sweep CSVs.

Learning-rate and budget checks:

```powershell
python "Milestone 3\videoCodec\video_codec.py" --reference "Milestone 3\videoBaseline\video_baseline_results\ref_rgb.npy" --widths 32 64 128 --bits 8 --learning-rates 0.00005 0.0001 0.0002 0.0005 0.001 --seeds 100 --steps 5000 --batch 2048 --threads 4 --header compact --out "reruns\tuning\video_lr_grid"
python "Milestone 3\videoCodec\video_codec.py" --reference "Milestone 3\videoBaseline\video_baseline_results\ref_rgb.npy" --widths 32 64 --bits 8 --learning-rates 0.002 0.005 --seeds 100 --steps 5000 --batch 2048 --threads 4 --header compact --out "reruns\tuning\video_lr_grid_high"
python "Milestone 3\videoCodec\video_codec.py" --reference "Milestone 3\videoBaseline\video_baseline_results\ref_rgb.npy" --widths 64 --bits 8 --learning-rates 0.0002 0.0005 0.001 --seeds 42 --steps 5000 --batch 2048 --threads 4 --header compact --out "reruns\tuning\video_lr_check"
python "Milestone 3\videoCodec\video_codec.py" --reference "Milestone 3\videoBaseline\video_baseline_results\ref_rgb.npy" --widths 128 --bits 8 --learning-rates 0.0002 0.0005 0.001 --seeds 42 --steps 5000 --batch 2048 --threads 4 --header compact --out "reruns\tuning\video_lr_check_w128"
python "Milestone 3\videoCodec\video_codec.py" --reference "Milestone 3\videoBaseline\video_baseline_results\ref_rgb.npy" --widths 64 128 --bits 8 --learning-rates 0.001 --seeds 42 --steps 20000 --batch 2048 --threads 4 --header compact --out "reruns\budget\video_budget_20k"
python "Milestone 3\videoCodec\video_codec.py" --reference "Milestone 3\videoBaseline\video_baseline_results\ref_rgb.npy" --widths 128 --bits 8 --learning-rates 0.0001 --seeds 42 --steps 20000 --batch 2048 --threads 4 --header compact --out "reruns\budget\video_budget_20k_w128"
python "Milestone 3\videoCodec\video_codec.py" --reference "Milestone 3\videoBaseline\video_baseline_results_flower\ref_rgb.npy" --widths 64 --bits 8 --learning-rates 0.0002 0.0005 0.001 --seeds 42 --steps 5000 --batch 2048 --threads 4 --header compact --out "reruns\tuning\video_lr_check_flower"
```

The flower-region LR check used x=840 and is not used in reported results.

### 4. Fourier-feature video

```powershell
python "Milestone 3\videoFourier\video_fourier.py" --reference "Milestone 3\videoBaseline\video_baseline_results\ref_rgb.npy" --widths 32 64 128 --bits 6 8 10 12 --seeds 42 43 44 --steps 5000 --batch 2048 --learning-rate 0.001 --threads 4 --out "reruns\video_fourier"
```

### 5. Entropy coding

```powershell
python "Milestone 3\image_entropy\image_entropy_ablation.py" "reruns\image_m3_w64" "reruns\image_entropy_w64" --ec-folder "Milestone 3"
python "Milestone 3\image_entropy\image_entropy_ablation.py" "reruns\image_m3_w32_w128" "reruns\image_entropy_w32_w128" --ec-folder "Milestone 3"
python "Milestone 3\videoCodec\entropy_coding.py" "reruns\video_siren_w32_w64" "reruns\video_siren_w128" --out "reruns\video_entropy" --results-csv "reruns\video_siren_final\video_final_results.csv"
```

`Milestone 3\image_entropy\results_m3_images_w64_ec` is superseded: it used the
old 76-byte header and is not used in reported 82-byte entropy results.

### 6. Extra JPEG grids

```powershell
python "Milestone 3\JPEG_Finer\jpeg_coverage.py" --dataset "Milestone 3\kodak_dataset" --m2-csv "Milestone 2\jpeg_all.csv" --out "reruns\JPEG_Finer"
python "Milestone 3\JPEG_Finer\jpeg_compare.py"
```

`jpeg_coverage.py` is guarded and will not overwrite an existing output.
`jpeg_compare.py` takes no arguments and currently has hardcoded committed
paths/output under `Milestone 3\JPEG_Finer\jpeg_coverage\matched`; it cannot
directly place a rerun output under `reruns\`.

### 7. Matched-rate tables

```powershell
python "Milestone 3\matched_images\matched_images.py" --neural "reruns\image_entropy_w32_w128\results.csv" "reruns\image_entropy_w64\results.csv" --hevc-sei "reruns\image_hevc_sei\hevc_all.csv" --hevc-nosei "reruns\image_hevc_nosei\hevc_all.csv" --jpeg "Milestone 2\jpeg_all.csv" --out "reruns\matched_images"
python "Milestone 3\matched_video\matched_video.py" --neural "reruns\video_siren_final\video_final_results.csv" --entropy "reruns\video_entropy\results.csv" --sei "reruns\videoBaseline\sei_full\x265_results.csv" --sei-extra "reruns\videoBaseline\sei_extra\x265_results.csv" --nosei "reruns\videoBaseline\nosei_full\x265_results.csv" --nosei-extra "reruns\videoBaseline\nosei_extra\x265_results.csv" --out "reruns\matched_video"
python "Milestone 3\videoFourier\match_fourier.py" --fourier "reruns\video_fourier\results.csv" --siren "reruns\video_siren_final\video_final_results.csv" --out "reruns\matched_video_fourier"
```

### 8. RD plots and tables

```powershell
python "Milestone 3\plot_rd_images.py" --neural "reruns\image_entropy_w32_w128\results.csv" "reruns\image_entropy_w64\results.csv" --jpeg "Milestone 2\jpeg_all.csv" --jpeg420 "reruns\JPEG_Finer\results\jpeg420.csv" --hevc-sei "reruns\image_hevc_sei\hevc_all.csv" --hevc-nosei "reruns\image_hevc_nosei\hevc_all.csv" --out "reruns\plots\rd_images"
python "Milestone 3\videoFourier\plot_rd_video.py" --neural "reruns\video_siren_final\video_final_results.csv" --fourier "Milestone 3\videoFourier\results_final\results.csv" --sei "reruns\videoBaseline\sei_full\x265_results.csv" --sei-extra "reruns\videoBaseline\sei_extra\x265_results.csv" --nosei "reruns\videoBaseline\nosei_full\x265_results.csv" --nosei-extra "reruns\videoBaseline\nosei_extra\x265_results.csv" --out "reruns\plots\rd_video"
python "Milestone 3\timing_table.py" --image-dirs "reruns\image_m3_w32_w128" "reruns\image_m3_w64" --image-entropy "reruns\image_entropy_w32_w128\results.csv" "reruns\image_entropy_w64\results.csv" --video-timing "reruns\video_siren_w32_w64\results.csv" "reruns\video_siren_w128\results.csv" --video-entropy "reruns\video_entropy\results.csv" --x265 "reruns\videoBaseline\sei_full\x265_results.csv" --jpeg-m2 "Milestone 2\jpeg_all.csv" --hevc-m2 "Milestone 2\hevc_all.csv" --out "reruns\tables\timing_table"
python "Milestone 3\qualitative_frames.py" --ref "Milestone 3\videoBaseline\video_baseline_results\ref_rgb.npy" --codec-dir "Milestone 3\videoCodec" --neural "w32_8bit=reruns\video_siren_w32_w64\w32_b8_lr0.001_s42.vnr" "w64_8bit=reruns\video_siren_w32_w64\w64_b8_lr0.001_s42.vnr" "w128_8bit=reruns\video_siren_w128\w128_b8_lr0.0001_s42.vnr" --x265 "x265_crf37_noSEI=Milestone 3\videoBaseline\m3_video_baseline_noinfo_extra\crf37.hevc" --worst-from w32_8bit --frames 0 15 29 --out "reruns\qualitative"

python "Milestone 3\videoFourier\video_fourier_table.py" --summary "reruns\matched_video_fourier\matched_video_fourier_summary.csv" --out-dir "reruns\tables"
python "Milestone 3\jpeg_table.py" --comparison "Milestone 3\JPEG_Finer\jpeg_coverage\matched\jpeg_comparison.csv" --out "reruns\tables\jpeg_table.tex"
python "Milestone 3\videoFourier\combined_table.py" --images "reruns\matched_images\matched_images_summary.csv" --images420 "Milestone 3\JPEG_Finer\jpeg_coverage\matched\420\matched_images_summary.csv" --video "reruns\matched_video\matched_video_summary.csv" --video-fourier "reruns\matched_video_fourier\matched_video_fourier_summary.csv" --grid full18 --main-bits 8 --out "reruns\tables\combined_table"
```

The final committed table set includes Fourier, but rerun outputs are kept in
`reruns\tables\`.

## Second patch

The second video patch is at `(1240, 320)`, 240x180, for frames 0 to 29. It
uses rule A15 in `PROTOCOL.md`: SIREN widths 32/64/128, 6/8/10/12-bit weights,
seeds 42/43/44, 5000 Adam steps, batch 2048, and 4 threads. The first-patch
learning rates remain unchanged: 0.001 for widths 32/64 and 0.0001 for width
128. These values are not tuned on the second patch.

### x265 baselines

Run both SEI-included and no-SEI baselines at the 16-CRF grid, then add CRF 37
and 38.

```powershell
python "Milestone 3\videoBaseline\videoBaseline.py" --yuv "Milestone 3\HoneyBee.yuv" --out "reruns\patch2\sei" --crop-x 1240 --crop-y 320 --frames 30 --width 240 --height 180 --fps 120 --crfs 10 12 14 16 18 20 25 27 28 30 32 33 35 40 45 51
python "Milestone 3\videoBaseline\videoBaseline.py" --yuv "Milestone 3\HoneyBee.yuv" --out "reruns\patch2\sei_x" --crop-x 1240 --crop-y 320 --frames 30 --width 240 --height 180 --fps 120 --crfs 37 38
python "Milestone 3\videoBaseline\videoBaseline_noinfo.py" --yuv "Milestone 3\HoneyBee.yuv" --out "reruns\patch2\nosei" --crop-x 1240 --crop-y 320 --frames 30 --width 240 --height 180 --fps 120 --crfs 10 12 14 16 18 20 25 27 28 30 32 33 35 40 45 51
python "Milestone 3\videoBaseline\videoBaseline_noinfo.py" --yuv "Milestone 3\HoneyBee.yuv" --out "reruns\patch2\nosei_x" --crop-x 1240 --crop-y 320 --frames 30 --width 240 --height 180 --fps 120 --crfs 37 38
```

The combined SEI and no-SEI baselines are:
`reruns\patch2\sei\x265_results.csv` plus `reruns\patch2\sei_x\x265_results.csv`,
and `reruns\patch2\nosei\x265_results.csv` plus
`reruns\patch2\nosei_x\x265_results.csv`.

### SIREN fits

```powershell
python "Milestone 3\videoCodec\video_codec.py" --reference "reruns\patch2\sei\ref_rgb.npy" --widths 32 64 --bits 6 8 10 12 --learning-rates 0.001 --seeds 42 43 44 --steps 5000 --batch 2048 --threads 4 --header compact --out "reruns\patch2\w32_w64"
python "Milestone 3\videoCodec\video_codec.py" --reference "reruns\patch2\sei\ref_rgb.npy" --widths 128 --bits 6 8 10 12 --learning-rates 0.0001 --seeds 42 43 44 --steps 5000 --batch 2048 --threads 4 --header compact --out "reruns\patch2\w128"

Import-Csv "reruns\patch2\w32_w64\results.csv","reruns\patch2\w128\results.csv" |
  Export-Csv "reruns\patch2\final.csv" -NoTypeInformation
```

### Entropy coding

```powershell
python "Milestone 3\videoCodec\entropy_coding.py" "reruns\patch2\w32_w64" "reruns\patch2\w128" --out "reruns\patch2\entropy" --results-csv "reruns\patch2\final.csv"
```

### Matched-rate table

```powershell
python "Milestone 3\matched_video\matched_video.py" --neural "reruns\patch2\final.csv" --entropy "reruns\patch2\entropy\results.csv" --sei "reruns\patch2\sei\x265_results.csv" --sei-extra "reruns\patch2\sei_x\x265_results.csv" --nosei "reruns\patch2\nosei\x265_results.csv" --nosei-extra "reruns\patch2\nosei_x\x265_results.csv" --out "reruns\patch2\matched"
```

### Qualitative frames

```powershell
python "Milestone 3\qualitative_frames.py" --ref "reruns\patch2\sei\ref_rgb.npy" --codec-dir "Milestone 3\videoCodec" --neural "w32_8bit=reruns\patch2\w32_w64\w32_b8_lr0.001_s42.vnr" "w64_8bit=reruns\patch2\w32_w64\w64_b8_lr0.001_s42.vnr" "w128_8bit=reruns\patch2\w128\w128_b8_lr0.0001_s42.vnr" --x265 "x265_crf30_noSEI=reruns\patch2\nosei\crf30.hevc" --worst-from w32_8bit --frames 0 15 29 --out "reruns\patch2\qualitative"
```

## Output locations

- Rerun image fits: `reruns\image_m3_w64\`, `reruns\image_m3_w32_w128\`.
- Rerun image entropy: `reruns\image_entropy_w64\`,
  `reruns\image_entropy_w32_w128\`.
- Rerun video baselines: `reruns\videoBaseline\`.
- Rerun SIREN: `reruns\video_siren_w32_w64\`,
  `reruns\video_siren_w128\`, `reruns\video_siren_final\`.
- Rerun Fourier video: `reruns\video_fourier\`.
- Rerun matched tables: `reruns\matched_images\`, `reruns\matched_video\`,
  `reruns\matched_video_fourier\`.
- Rerun plots/tables: `reruns\plots\`, `reruns\tables\`.

Do not overwrite `results_final`, `video_baseline_results`,
`Milestone 2\results_m3_images_*`, or any other committed/frozen result folder.

## Seeds and hyperparameters

- Image Fourier: seed 42, 5000 Adam steps, learning rate 0.001, batch 2048,
  widths 32/64/128, bits 6/8/10, 4 threads.
- SIREN video: seeds 42/43/44, 5000 steps, batch 2048, widths 32/64/128,
  bits 6/8/10/12; learning rate 0.001 for widths 32/64 and 0.0001 for width 128.
- Fourier video: seeds 42/43/44, 5000 steps, batch 2048, widths 32/64/128,
  bits 6/8/10/12, learning rate 0.001, 4 threads.
- x265: medium preset, yuv444p, no B frames, keyint/min-keyint 30,
  scenecut 0, pools 4, frame-threads 1.
