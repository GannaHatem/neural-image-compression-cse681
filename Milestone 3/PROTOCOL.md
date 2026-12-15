# M3 Evaluation Protocol

Written on 2026-12-07, before any of the new M3 runs listed below.
Committed to the repository so the commit date documents that these rules were fixed first.
Later changes are recorded only in the "Amendments" section at the end, each with a date and a reason. The original rules are kept in place and are reported alongside any amended rule (Section 9).

## Scope and honesty note

The following already existed when this file was written and are frozen as they are: the final video sweep (`results_final`: `video_timing_w32_w64`, `video_timing_w128`, `entropy_final`, `video_final_results.csv`), the tuning runs, the budget runs, and the archive. The author had seen these results. The rules below therefore govern only the **new** runs: the extra x265 CRF points, the Kodak entropy-coding ablation, and the final figures and tables. New runs go into new folders and never overwrite `results_final`.

## 1. Data and references

- Images: Kodak, all 24 images, original resolution, original 8-bit RGB as reference (as in M2).
- Video: UVG HoneyBee, first 30 frames, 240x180 crop at (580, 450), reference stored in `ref_rgb.npy` and treated as immutable.
- Every codec reconstructs exactly the same reference data.

## 2. Metrics (same as the M2 report unless stated)

- **PSNR:** 10 log10(255^2 / MSE) in RGB, with MSE averaged over all pixels and all three channels.
  - Images: PSNR per image; tables report the arithmetic mean over images.
  - Video: PSNR of the MSE over all 30 frames, all pixels and all channels (column `psnr_db`). Mean per-frame PSNR (`psnr_mean_frame_db`) may be reported as a secondary column only.
- **Rate (bpp):** 8 x file bytes / (H x W) for images; 8 x file bytes / (30 x H x W) for video. File bytes include every header and all metadata needed for standalone decoding. For x265, the raw HEVC stream (`-f hevc`, Annex-B, no container) including parameter-set headers and the x265 version/options SEI message.
- **x265 PSNR:** decoded frames converted to RGB and compared against the reference. This is verified by reading the script before any new CRF is run. The outcome of that check is in Amendment A3.
- **SSIM and compression ratio are not used.**

## 3. Configurations

- **Video neural codec:** SIREN on (x, y, t), widths 32/64/128, weight bits 6/8/10/12, seeds 42/43/44, 5,000 steps, learning rate per width as already chosen (1e-3 for w32 and w64, 1e-4 for w128). No change is made after seeing results.
- **x265:** preset medium, yuv444p, bframes=0, keyint=30, min-keyint=30, scenecut=0, pools=4, frame-threads=1.
  - Original rule (2026-12-07): every CRF on the existing grid plus 32, 33, 37, 38. All points are reported. None are dropped. The new points are a coverage extension of the CRF grid, not tuning.
  - This CRF list was revised before any new CRF was run; see Amendment A2. The original list is still reported.
- **Images (regenerated, because the M2 packed files were lost):** Fourier-feature MLP exactly as in M2 (5,000 Adam steps, lr 1e-3, batch 2048, seed 42, 6/8/10-bit weights), all 24 images, width 64 first; widths 32 and 128 only if time allows. These are new fits. They are reported as new fits and not as the M2 files, and small differences from the M2 table are expected.
  - Fourier features use frequencies 2^k * pi, k = 0, ..., 7, as implemented in `m2_codec.py` (repository path to be filled in; the previous relative link pointed outside the repository).
  - Status: widths 32, 64 and 128 were all completed (Amendment A4).

## 4. Matching to the baseline

- x265 PSNR is interpolated linearly against log10(rate) between measured x265 points only.
- No extrapolation. A neural point whose PSNR is not bracketed by two measured x265 points is reported as "unsupported", not omitted.
- The number of supported points is stated for every comparison.
- Matched-rate results are reported for both the original x265 grid and the refined grid (Amendment A2).

## 5. Aggregation

- Neural video results: mean and sample standard deviation over seeds 42, 43, 44 (n = 3). Standard deviations only; no confidence intervals or significance claims.
- Frames are not treated as independent runs; no error bars are built from frames.
- x265: the measured value per CRF.
- Images: mean over the 24 images; per-image results are kept in the CSV.

## 6. Entropy-coding ablation

- The raw and the entropy-coded file are both written from the same quantized integer symbols of the same fit.
- Baseline size is the raw file with the compact header, never the JSON-header file, so header savings are not credited to entropy coding. The compact header is 82 bytes for all formats (Amendment A1).
- Lossless check: decoded symbols are identical to the packed symbols. Any file that fails stays in the table and is marked as failed.
- Reported: percent saved = (raw bytes - entropy bytes) / raw bytes, per image, as mean and range, together with the number of images whose file got larger.

## 7. Timing

- Training time is reported separately from quantization, entropy-coding and decoding time.
- The clean-session timings (13.5 / 18.2 / 31.6 s for widths 32 / 64 / 128) are used for video. Timing noise on this laptop is about 20 to 30 percent, so no speed claim finer than that is made.
- Image fits and video fits ran on different machines or sessions; hardware is stated per table row and timings are not compared across them.
- x265 encode time is the wall clock of the ffmpeg process (includes process overhead). The full refined grid is run in one session with the CPU otherwise idle and the charger connected, so all x265 timings come from the same machine state. Timings of the earlier x265 run are not mixed with it.

## 8. Qualitative frames

- Frames 0, 15 and 29, seed 42, plus the lowest-PSNR frame of that run. Chosen now, before looking at any reconstruction.

## 9. Changes and skipped work

- If a rule must change, it is changed in a new commit with the reason, and the original rule is also reported.
- Any planned experiment that is not done is listed under "Not done" in the report. Currently optional and likely to be cut: the Fourier-feature (x, y, t) video variant.

## Amendments

### A1. Header size (2026-12-07)
The compact image header was changed from 76 to 82 bytes so that it matches the video VNR2 layout. All formats (VNR2, VNR3, IMR2, IMR3) now have an 82-byte header; this was checked independently on 504 files. Reason: one header size across image and video makes the byte accounting uniform. The entropy-coding baseline (Section 6) uses the 82-byte raw file.

### A2. x265 CRF coverage (2026-12-08, before any new CRF was run)
What was known when this was written: the existing x265 grid (CRF 10, 12, 14, 16, 18, 20, 25, 30, 35, 40, 45, 51) and the neural 8-bit PSNR bracket of 28.10 to 32.05 dB. The new points' results were not known.

The segment of the existing grid that spans the bracket is CRF 25 to 35 (32.75, 30.28, 27.66 dB). Both adjacent gaps exceed 2 dB (2.47 and 2.62), so the integer CRFs adjacent to each midpoint are added: **27, 28, 32, 33**. This replaces the original addition list (32, 33, 37, 38) for these reasons:
- CRF 37 and 38 lie between CRF 35 (27.66 dB) and CRF 40 (25.27 dB), entirely below the lowest neural PSNR (28.10 dB), so they cannot affect any interpolation.
- CRF 27 and 28 were missing from the original list although the 25 to 30 gap contains the 31.41 dB neural point.

The rule used: within the segment spanning the bracket, add the integer CRFs nearest the midpoint of every adjacent gap larger than 2 dB; otherwise add nothing. No other CRFs are added; all CRFs are reported; none are dropped. Matched-rate results are reported for the original grid and for the refined grid. PSNR against log-rate is concave, so a chord over a wide gap lies below the true curve; refinement can therefore only raise the x265 interpolation or leave it unchanged, so it cannot favour the neural codec.

Final refined grid: CRF 10, 12, 14, 16, 18, 20, 25, 27, 28, 30, 32, 33, 35, 40, 45, 51.

### A3. x265 script check (2026-12-08)
Reading `videoBaseline.py` confirmed:
- PSNR is computed in RGB (decoded to rgb24) from the MSE over all 30 frames, all pixels and all channels. Per-frame mean is logged separately.
- bpp = 8 x raw HEVC stream bytes / (30 x 180 x 240); the stream is written with `-f hevc`, so parameter sets are included.
- The script regenerates the reference from the YUV and overwrites `ref_rgb.npy` in its output folder. Its default crop-x is 840, not 580. The rerun therefore passes `--crop-x 580 --crop-y 450` explicitly and writes to a new folder, never to `results_final`.

Checks to complete after the rerun (record the results here):
- `ref_rgb.npy` of the rerun is bit-identical to the frozen reference: yes, (30, 180, 240, 3) (30, 180, 240, 3) True
- `protocol.json` shows crop 580/450: yes, SHA: 8be785ecda1ebd40c5f61eeb888e96e2a4e727f66967000cc3bc957e35eafb6b
- bytes and `psnr_db` of the 12 original CRFs equal the earlier CSV exactly (frame-threads=1 should be deterministic; only timings may differ): yes, exaclty.

Known penalty: the raw stream contains x265's version/options SEI message. At the lowest rates (CRF 51 is about 3.3 kB) it is a noticeable share, while the neural header is 82 bytes. It stays in the primary numbers (headers included, as in M2). Its size is measured with a separate run using `no-info=1` and stated in the limitations. If a no-SEI column is shown, it is labelled supplementary and never replaces the primary result.

### A4. Image ablation status (2026-12-08)
Widths 32, 64 and 128 at 6, 8 and 10 bits were all run on all 24 Kodak images (not only width 64). The new fits used the unmodified M2 code and agree with the M2 table to within 0.05 dB in mean PSNR. They are reported as new fits.

### A5. Supplementary no-SEI run (2026-12-09, before it was run)

To measure the size of x265's version/options SEI message, CRF 35, 40, 45 and 51 are re-encoded with no-info=1 in a separate folder (m3_video_baseline_noinfo). This is supplementary. The primary x265 numbers keep the SEI, and the no-SEI results are never substituted into the main comparison. Pixels are expected to be identical, so only bytes and bpp should change.

### A6. No-SEI baselines (2026-12-09, before the runs)

The no-SEI run showed that the x265 SEI message is 2,337 bytes in the video streams (constant at CRF 35, 40, 45 and 51). The SEI is not needed for decoding, so both the SEI-included and the no-SEI x265 numbers are reported side by side. Both x265 grids are re-run with no-info=1: the video grid for all 16 CRFs, and the image HEVC grid on all 24 Kodak images. The pre-declared SEI-included numbers are kept. Claims favouring the neural codec are based on the no-SEI numbers. The interpolation rules (Section 4) are unchanged

### A7. Image SEI size and primary comparison column (2026-12-09, before any matched-rate table was computed)

The no-SEI image run (results_hevc_m2_noinfo, 144 files) showed that the x265 SEI is 2,325 bytes in every image stream (the video streams: 2,337 bytes), with identical PSNR. Matched-rate comparisons are reported in two columns. (1) Primary: compact 82-byte-header neural files against no-SEI x265, so that every file counts only the bytes needed for decoding. (2) Secondary: the M2 convention, JSON-header neural files against x265 with the SEI. Supported-image counts are stated for both. Removing the SEI lowers the HEVC rate by 0.047 bpp per image and so widens the HEVC lead on images, while on video it narrows the neural codec's advantage, so the primary column was not chosen to favour the neural codec. The Section 4 interpolation rules are unchanged.

### A8. Rate-domain coverage; CRF 37 and 38 restored (2026-12-09, before they were run)

A2 chose extra CRFs from the PSNR gaps around the neural PSNR bracket and concluded that CRF 37 and 38 could not affect any interpolation. Section 4 matches at the neural rate. On the no-SEI grid the width-32 neural rate (about 0.015 bpp, from the frozen results) lies between x265 CRF 35 (0.0169 bpp, 27.66 dB) and CRF 40 (0.0097 bpp, 25.27 dB), a 2.39 dB gap, so the A2 rule selects that segment. The original Section 3 list is therefore completed: CRF 37 and 38 are run for both the SEI and the no-SEI grid. All points are reported. Refinement can only raise the x265 interpolation or leave it unchanged. Matched-rate tables report the 16-point grid and the 18-point grid (10, 12, 14, 16, 18, 20, 25, 27, 28, 30, 32, 33, 35, 37, 38, 40, 45, 51).

### A9. Video matched-rate table (2026-12-09, before it was computed)

Neural video points: SIREN, widths 32/64/128, weight bits 6/8/10/12, seeds 42/43/44, compact 82-byte files from results_final/video_final_results.csv. Matching follows Section 4: x265 PSNR is interpolated against log10(rate) at each neural rate, per seed, with no extrapolation; rates outside the measured x265 range are reported as unsupported. Seeds are aggregated as mean and sample standard deviation over the supported seeds, with n of 3 stated. Primary column: no-SEI x265 grid. Secondary column: SEI x265 grid. Both use the same compact neural file, since no JSON-header video file exists. The x265 grids reported are the original 12 CRFs, the refined 16 (A2) and the 18 (A8). Secondary summary: rate ratio = neural rate / x265 rate at the neural PSNR, supported only if the neural PSNR is within the measured x265 range. The entropy-coded neural files (entropy_final, ec_bytes) are reported as a third, labelled column against the no-SEI grid; this is an ablation, and no headline claim rests on it alone.

### A10. Correction to A2/A8 (2026-12-11)

A2 and A8 stated that grid refinement can only raise the x265 interpolation. This was an expectation based on concavity, not a guarantee, and the results show it does not hold everywhere: for example, in the primary column w64/6-bit moved from -4.80 to -4.76 dB. All changes between the 12-point and the 18-point grid are 0.10 dB or less in the primary column (0.03 dB for the headline w32/8-bit row). All grids are reported.   

### A11. Qualitative frames configuration (2026-12-11, before any reconstruction was viewed)

Section 8 fixes the frames (0, 15, 29, and the lowest per-frame-PSNR frame) and seed 42 but not the configuration. Rows shown: the original; SIREN w32, w64 and w128 at 8-bit weights, seed 42, compact files; and the no-SEI x265 stream whose measured rate is nearest the w32/8-bit neural rate (smallest absolute bpp difference among the 18 measured CRFs). The worst frame is the lowest per-frame RGB PSNR of the w32/8-bit seed-42 run; the same frame index is shown in every row, and each cell shows that row's PSNR for that frame. The captions describe what is shown, including failures.

### A12. Correction to Section 7 (2026-12-12; written after the timing table was computed, it records facts and sets no rule)

Section 7 said that image fits and video fits ran on different machines or sessions. The image refits (7 to 8 Dec) and the video fits ran on the same laptop (Core i7-1165G7, 4 cores/8 threads, 16 GB, Windows 11 Home; Python 3.11.9, PyTorch 2.7.1, NumPy 2.4.4), in different sessions. The image refits were not run in a controlled session. Per-image fit times (n = 24 per width) were 10.7 to 26.1 s at width 32 (median 14.1), 18.6 to 125 s at width 64 (median 57.5) and 27.2 to 42.4 s at width 128 (median 32.2). The width-64 median exceeds the width-128 median, which cannot hold in a controlled run, so the width-64 refits were affected by background load. Image fit times are reported as median (min to max); no speed claim rests on them and the width-64 median is not interpreted. The M2 timings come from a different run and are reported separately.   

### A13. JPEG coverage and chroma subsampling (2026-12-12, before any new JPEG point was encoded)

What was known when this was written: the matched-rate results against the original JPEG 4:4:4 grid (Q 1, 3, 5, 10, 20, 30, 50, 70, 90). The only configuration above JPEG is width 64 with 10-bit weights: +2.14 dB on 18 of 24 images (primary column) and +1.06 dB on 21 of 24 (secondary column). Its mean rate (0.2719 bpp compact, 0.288 bpp M2 convention) is at the low-rate end of the JPEG grid, where the grid is sparse. 4:4:4 is also not the usual low-rate JPEG setting. No result for the new points was known. The direction of their effect is not guaranteed.

New baselines, all 24 images, same settings as m2_codec.py (Pillow JPEG, only quality and subsampling set; bytes of the whole JPEG file; RGB PSNR):

4:4:4 refined: the original nine qualities plus Q 2, 4, 6, 7, 8 and 9.
4:2:0 (supplementary): Q 1 to 10 in steps of 1, plus 20, 30, 50, 70 and 90.

Before the new points are encoded, all 216 original records are re-encoded and must have the same file size and the same PSNR (within 1e-9 dB) as jpeg_all.csv; otherwise nothing is written.

Matching follows Section 4 (linear in PSNR against log10(rate), no extrapolation, unsupported points counted), using matched_images.py unchanged. All measured points are used, sorted by rate and then PSNR; none are removed (no hull or Pareto filtering).

Reporting: all nine configurations, both neural columns (primary and secondary) and all three JPEG grids are reported. The original 4:4:4 grid remains the primary result; the refined 4:4:4 and 4:2:0 results are added beside it. Each cell states the supported count, the mean difference, and the number of images where the neural codec is higher. Because the supported images can differ between grids, the mean over the images supported by all three grids is also reported. A statement that the neural codec beats JPEG is made only for the grids on which the mean difference is positive, and names them; if it is not positive on all three, the unqualified statement is not used.

### A14. Fourier-feature video variant (2026-12-12, before any fit on the video patch)

What was known when this was written: all SIREN video, x265 and matched-rate results. No Fourier-feature model had been fitted to the video patch. The scripts were tested only on synthetic pixels. Section 9 listed this variant as optional; it is now attempted, with a hard stop at 22:00 (Cairo) on 2026-12-13. If all nine fits are not complete and checked by then, it is listed under "Not done" and no partial result is reported.

- Model: m2_codec.FourierMLP with a third input. Features sin and cos of 2^kpiv, k = 0..7, for v in (x, y, t) in [0, 1] (48 features), three ReLU layers of width w, sigmoid output, PyTorch default initialisation. Parameters: 3,779 / 11,651 / 39,683 for w = 32 / 64 / 128.
- Training: widths 32, 64, 128; seeds 42, 43, 44; 5,000 Adam steps; learning rate 1e-3 for all widths (as in M2); batch 2,048; 4 threads. No tuning, no change after seeing results, no added seeds or reruns for quality.
- Weights: 6, 8, 10 and 12 bits from the same fit; 82-byte header (stream id VNF2); no entropy coding. Same reference pixels (SHA-256 checked by the script). Every PSNR is from a file that was written and decoded.
- Timing: one session, charger connected, other applications closed; training, encoding and decoding reported separately.
- Matching: functions of matched_video.py unchanged (A9): three x265 grids, primary (no SEI) and secondary (SEI), per seed, mean and sample standard deviation over supported seeds, rate ratio as secondary summary.
- Reporting: all 36 files and all grids, shown beside the SIREN rows, with a labelled line on the video RD plot. SIREN remains the main video model and the headline is not moved to the other model after seeing results.
- Interpretation limits, fixed in advance: this compares two configurations, not one factor. They differ in activation, input encoding, coordinate range, initialisation, output layer, parameter count at equal width, and learning-rate selection (SIREN's was chosen on this patch with a tuning seed; this model's was not). Also, with 30 frames the temporal frequencies k = 5, 6, 7 advance by more than pi per frame, so they alias in t. This is kept as part of the unchanged M2 settings.

### A15. Second video patch (2026-12-15; written before any codec run on this patch, it sets the rules for the run)

All video results so far come from one patch at (580, 450). One further patch is added at (1240, 320), 240x180, frames 0 to 29, the window with the highest detail value in the content-only scan (7.90, against 5.07 for the first patch). It is chosen for detail only; no codec result was used. The settings are unchanged: SIREN widths 32, 64 and 128; 6, 8, 10 and 12 bits; seeds 42, 43 and 44; 5,000 steps; batch 2,048; compact header. The learning rates stay at 1e-3 (widths 32 and 64) and 1e-4 (width 128). They were selected on the first patch and are not tuned on this one. x265 uses the same settings and the same CRF values, with and without the SEI message. Matching follows Section 4 with no extrapolation, mean and sample sd over supported seeds, and the primary column is compact files against no-SEI x265 on the 18-point grid. All twelve settings are reported whatever the outcome, and entropy-coded files are reported as a labelled ablation. The first patch remains the headline result; the two patches are reported separately and not averaged. Qualitative frames are 0, 15, 29 and the worst frame of the width-32, 8-bit, seed-42 run, with the measured no-SEI x265 CRF nearest its rate. Fit times are recorded and not interpreted.