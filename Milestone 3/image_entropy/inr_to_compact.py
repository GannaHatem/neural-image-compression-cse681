"""Read M2 INR1 files, check them, and write a compact-header raw version.

Only numpy is needed. Run from anywhere:
  python inr_to_compact.py IN_FOLDER OUT_FOLDER [--verify-weights M2_CODE_FOLDER]
No existing file is modified. The compact files hold exactly the same quantized
integer symbols and endpoints as the .inr files; only the JSON header is replaced.
Layout IMR2 (82-byte header, identical in size and field structure to the video VNR2 header):
  magic 'IMR2'(4) | arch u8 (=2, Fourier MLP; video SIREN is 1) | bits u8 | hidden width u16 | frames u16 (=1)
  | height u16 | width_px u16 | p f32 (number of Fourier frequencies, 8.0; the video stores w0 here)
  | 8 x (lo f32, hi f32) | payload (bit-packed, MSB first, each tensor padded to a whole byte, as INR1).
"""
import csv, json, struct, sys
from pathlib import Path
import numpy as np

HDR = struct.Struct('<4sBBHHHHf')   # 18 bytes + 8*8 endpoint bytes = 82, same as video VNR2
MAGIC = b'IMR2'
ARCH_FOURIER = 2

def pack_header(magic, meta):
    return HDR.pack(magic, ARCH_FOURIER, meta['bits'], meta['width'], 1, meta['h'], meta['w'],
                    float(meta['frequencies']))

def unpack_header(raw):
    magic, arch, bits, width, frames, h, w, p = HDR.unpack(raw[:HDR.size])
    if arch != ARCH_FOURIER or frames != 1:
        raise ValueError('unsupported header')
    return magic, dict(bits=bits, width=width, h=h, w=w, frequencies=int(round(p)))

def layout(width, freq):
    f = 4 * freq
    return [('net.0.weight', (width, f)), ('net.0.bias', (width,)),
            ('net.2.weight', (width, width)), ('net.2.bias', (width,)),
            ('net.4.weight', (width, width)), ('net.4.bias', (width,)),
            ('net.6.weight', (3, width)), ('net.6.bias', (3,))]

def pack_symbols(q, bits):
    b = ((q[:, None].astype(np.int64) >> np.arange(bits - 1, -1, -1)) & 1).astype(np.uint8)
    return np.packbits(b.ravel()).tobytes()

def unpack_symbols(buf, count, bits):
    b = np.unpackbits(np.frombuffer(buf, dtype=np.uint8))[:count * bits].reshape(count, bits)
    return (b.astype(np.uint32) * (1 << np.arange(bits - 1, -1, -1))).sum(1).astype(np.uint16)

def read_inr(path):
    raw = Path(path).read_bytes()
    if raw[:4] != b'INR1':
        raise ValueError('not INR1')
    n = struct.unpack('<I', raw[4:8])[0]
    meta = json.loads(raw[8:8 + n]); pos = 8 + n
    bits = meta['bits']; tensors = []
    for t in meta['tensors']:
        count = int(np.prod(t['shape'])); size = t['bytes']
        packed = raw[pos:pos + size]; pos += size
        q = unpack_symbols(packed, count, bits)
        if pack_symbols(q, bits) != packed:
            raise ValueError('repack differs for ' + t['name'])
        tensors.append(dict(name=t['name'], shape=tuple(t['shape']), lo=t['lo'], hi=t['hi'], q=q))
    if pos != len(raw):
        raise ValueError('unexpected payload length')
    return meta, tensors, len(raw), n

def write_compact(meta, tensors):
    exp = layout(meta['width'], meta['frequencies'])
    assert [(t['name'], t['shape']) for t in tensors] == exp, 'tensor order/shape differs from layout'
    out = bytearray(pack_header(MAGIC, meta))
    for t in tensors:
        out += struct.pack('<ff', t['lo'], t['hi'])
    for t in tensors:
        out += pack_symbols(t['q'], meta['bits'])
    return bytes(out)

def read_compact(raw):
    magic, m = unpack_header(raw)
    if magic != MAGIC:
        raise ValueError('not IMR2')
    bits, freq, width = m['bits'], m['frequencies'], m['width']
    lay = layout(width, freq); pos = HDR.size; ends = []
    for _ in lay:
        ends.append(struct.unpack('<ff', raw[pos:pos + 8])); pos += 8
    tensors = []
    for (name, shape), (lo, hi) in zip(lay, ends):
        count = int(np.prod(shape)); size = (count * bits + 7) // 8
        tensors.append(dict(name=name, shape=shape, lo=lo, hi=hi, q=unpack_symbols(raw[pos:pos + size], count, bits)))
        pos += size
    if pos != len(raw):
        raise ValueError('unexpected payload length')
    return m, tensors

def dequant(t, bits):
    return (t['lo'] + t['q'].astype(np.float64) / ((1 << bits) - 1) * (t['hi'] - t['lo'])).reshape(t['shape']).astype(np.float32)

def main():
    args = sys.argv[1:]
    if len(args) < 2:
        sys.exit(__doc__)
    src, dst = Path(args[0]), Path(args[1])
    code = Path(args[args.index('--verify-weights') + 1]) if '--verify-weights' in args else None
    if code:
        sys.path.insert(0, str(code)); import m2_codec, torch
    if not src.is_dir():
        sys.exit('Input folder not found: ' + str(src.resolve()))
    rows = []
    for p in sorted(src.rglob('*.inr')):
        meta, tensors, inr_bytes, json_bytes = read_inr(p)
        comp = write_compact(meta, tensors)
        m2, t2 = read_compact(comp)
        assert m2['bits'] == meta['bits'] and m2['width'] == meta['width']
        for a, b in zip(tensors, t2):
            assert a['name'] == b['name'] and a['lo'] == b['lo'] and a['hi'] == b['hi'] and np.array_equal(a['q'], b['q']), 'round trip differs: ' + str(p)
        if code:
            model, _ = m2_codec.load_codec(p); params = dict(model.named_parameters())
            for t in tensors:
                assert np.array_equal(params[t['name']].detach().numpy(), dequant(t, meta['bits'])), 'weights differ: ' + t['name']
        out = dst / p.relative_to(src).with_suffix('.imr'); out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(comp)
        rows.append(dict(image=p.parent.name, file=p.name, bits=meta['bits'], inr_bytes=inr_bytes,
                         json_header_bytes=json_bytes, compact_bytes=len(comp)))
    if not rows:
        sys.exit('No .inr files found under ' + str(src.resolve()))
    dst.mkdir(parents=True, exist_ok=True)
    with (dst / 'compact_sizes.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print('files', len(rows), 'all symbol round trips identical' + (', weights identical to load_codec' if code else ''))
    for b in sorted({r['bits'] for r in rows}):
        s = [r for r in rows if r['bits'] == b]
        print(b, 'bits: mean inr', round(np.mean([r['inr_bytes'] for r in s]), 1), 'mean compact', round(np.mean([r['compact_bytes'] for r in s]), 1))

if __name__ == '__main__':
    main()