"""Lossless entropy-coding ablation on the regenerated M2 Kodak fits (IMR2 -> IMR3).

Same coder as the video ablation (your entropy_coding.py is imported, not copied): per tensor either
uniform ("raw") or a zero-mean Laplace model with one float16 scale, whichever is cheaper including the
2-byte scale; one mask byte; one 48-bit arithmetic coder over all tensors.
IMR3 layout = IMR2 layout (12-byte header + 8 x (lo,hi) float32) | mask byte | float16 scales | AC stream.

The baseline is the raw compact-header file (IMR2) built from the same symbols, never the JSON-header .inr.
Lossless check: the decoded symbols rebuild the IMR2 file byte for byte.

Usage:
  python image_entropy_ablation.py INR_FOLDER OUT_FOLDER --ec-folder FOLDER_WITH_entropy_coding.py
"""
import argparse, csv, struct, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'Milestone 2'))
import inr_to_compact as ic

MAGIC_EC = b'IMR3'

def encode_imr3(meta, tensors, ec):
    bits = meta['bits']; levels = (1 << bits) - 1
    plan, scales, mask = [], [], 0
    for i, t in enumerate(tensors):
        q, lo, hi = t['q'], t['lo'], t['hi']
        chosen = None
        if q.size >= 2 and hi > lo:
            values = lo + q.astype(np.float64) * (hi - lo) / levels
            scale16 = np.float16(np.mean(np.abs(values)))
            if np.isfinite(scale16) and scale16 > 0:
                cum, ftab = ec.tensor_model(bits, lo, hi, scale16)
                cost = float(-np.log2(ftab[q] / ec.FREQ_TOTAL).sum()) + 16
                if cost < q.size * bits:
                    chosen = (scale16, cum)
        if chosen is None:
            plan.append((q, None, bits))
        else:
            mask |= 1 << i
            scales.append(chosen[0])
            plan.append((q, chosen[1], bits))
    blob = bytearray(ic.HDR.pack(MAGIC_EC, bits, meta['frequencies'], meta['width'], meta['w'], meta['h']))
    for t in tensors:
        blob += struct.pack('<ff', t['lo'], t['hi'])
    blob.append(mask)
    for s in scales:
        blob += struct.pack('<e', float(s))
    blob += ec.ac_encode(plan)
    return bytes(blob), bin(mask).count('1')

def decode_imr3(raw, ec):
    magic, bits, freq, width, W, H = ic.HDR.unpack(raw[:ic.HDR.size])
    if magic != MAGIC_EC:
        raise ValueError('not IMR3')
    lay = ic.layout(width, freq); pos = ic.HDR.size; ends = []
    for _ in lay:
        ends.append(struct.unpack_from('<ff', raw, pos)); pos += 8
    mask = raw[pos]; pos += 1
    plan = []
    for i, ((name, shape), (lo, hi)) in enumerate(zip(lay, ends)):
        count = int(np.prod(shape))
        if mask >> i & 1:
            scale16 = np.float16(struct.unpack_from('<e', raw, pos)[0]); pos += 2
            plan.append((count, ec.tensor_model(bits, lo, hi, scale16)[0], bits))
        else:
            plan.append((count, None, bits))
    decoded = ec.ac_decode(raw[pos:], plan)
    meta = dict(bits=bits, frequencies=freq, width=width, w=W, h=H)
    tensors = [dict(name=n, shape=s, lo=lo, hi=hi, q=q.astype(np.uint16))
               for (n, s), (lo, hi), q in zip(lay, ends, decoded)]
    return meta, tensors

def psnr_lookup(folder, width, bits, cache):
    p = folder / f'width{width}.csv'
    if p not in cache:
        cache[p] = list(csv.DictReader(p.open(newline=''))) if p.exists() else []
    for r in cache[p]:
        if int(float(r['bits'])) == bits:
            return r.get('psnr_db', '')
    return ''

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('src', type=Path); ap.add_argument('out', type=Path)
    ap.add_argument('--ec-folder', type=Path, required=True)
    a = ap.parse_args()
    if not a.src.is_dir():
        sys.exit('Input folder not found: ' + str(a.src.resolve()))
    sys.path.insert(0, str(a.ec_folder.resolve()))
    import entropy_coding as ec
    files = sorted(a.src.rglob('*.inr'))
    if not files:
        sys.exit('No .inr files found under ' + str(a.src.resolve()))
    rows, cache = [], {}
    for p in files:
        meta, tensors, inr_bytes, _ = ic.read_inr(p)
        raw = ic.write_compact(meta, tensors)
        t0 = time.perf_counter(); blob, modeled = encode_imr3(meta, tensors, ec); te = time.perf_counter() - t0
        t0 = time.perf_counter(); m2, t2 = decode_imr3(blob, ec); td = time.perf_counter() - t0
        lossless = ic.write_compact(m2, t2) == raw
        d = a.out / 'imr3' / p.parent.name; d.mkdir(parents=True, exist_ok=True)
        (d / (p.stem + '.imr3')).write_bytes(blob)
        pix = meta['w'] * meta['h']
        rows.append(dict(image=p.parent.name, bits=meta['bits'], width=meta['width'], inr_bytes=inr_bytes,
                         raw_bytes=len(raw), ec_bytes=len(blob),
                         saving_pct=f'{100 * (1 - len(blob) / len(raw)):.3f}',
                         bpp_raw=f'{8 * len(raw) / pix:.6f}', bpp_ec=f'{8 * len(blob) / pix:.6f}',
                         modeled_tensors=modeled, encode_seconds=f'{te:.3f}', decode_seconds=f'{td:.3f}',
                         lossless=lossless, psnr_db=psnr_lookup(p.parent, meta['width'], meta['bits'], cache)))
        print(p.parent.name, p.name, len(raw), '->', len(blob), 'lossless', lossless, flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    with (a.out / 'results.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    lines = ['bits  n  raw_B    ec_B   saving%(mean)  std   min    max   images_larger  bpp_raw  bpp_ec  all_lossless']
    for b in sorted({r['bits'] for r in rows}):
        s = [r for r in rows if r['bits'] == b]; sv = np.array([float(r['saving_pct']) for r in s])
        lines.append(f"{b:4d} {len(s):2d} {np.mean([r['raw_bytes'] for r in s]):7.1f} {np.mean([r['ec_bytes'] for r in s]):7.1f} "
                     f"{sv.mean():9.2f} {sv.std(ddof=1) if len(sv) > 1 else 0:7.2f} {sv.min():6.2f} {sv.max():6.2f} "
                     f"{sum(r['ec_bytes'] > r['raw_bytes'] for r in s):8d} {np.mean([float(r['bpp_raw']) for r in s]):9.4f} "
                     f"{np.mean([float(r['bpp_ec']) for r in s]):7.4f}  {all(r['lossless'] for r in s)}")
    txt = '\n'.join(lines); (a.out / 'summary.txt').write_text(txt + '\n'); print('\n' + txt)
    if not all(r['lossless'] for r in rows):
        sys.exit('ERROR: at least one file did not round-trip losslessly')

if __name__ == '__main__':
    main()
