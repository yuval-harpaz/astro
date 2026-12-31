#!/usr/bin/env python3
"""Roman level-3 images as FITS: the image and a header (sky position, filter, exposure), cut out of STScI's ASDF files on S3 or MAST
without downloading the rest of each file. Made by https://yuval-harpaz.github.io/astro/roman_latest_release.html

Run it in the folder the files should go to:   python3 roman_fits.py
Run it again to go on after a stop: files that are there are skipped. Only Python 3.7+ is needed; with "pip install lz4" the
unpacking is faster. Credit for the data: NASA, STScI."""
import array
import math
import os
import re
import struct
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

AT_ONCE = 4  # files downloaded at the same time
FILES = """
@FILES@
"""

try:
    from lz4.block import decompress
except ImportError:
    def decompress(b, uncompressed_size):
        """An LZ4 block, in plain Python"""
        out, i, n = bytearray(), 0, len(b)
        while i < n:
            token = b[i]
            i += 1
            k = token >> 4
            if k == 15:
                while True:
                    c = b[i]
                    i += 1
                    k += c
                    if c != 255:
                        break
            out += b[i:i + k]
            i += k
            if i >= n:
                break
            back = b[i] | b[i + 1] << 8
            i += 2
            k = token & 15
            if k == 15:
                while True:
                    c = b[i]
                    i += 1
                    k += c
                    if c != 255:
                        break
            k += 4
            start = len(out) - back
            if back >= k:
                out += out[start:start + k]
            else:  # the copy overlaps itself: a repeated pattern
                out += (out[start:] * (k // back + 1))[:k]
        return bytes(out)


class Redirect(urllib.request.HTTPRedirectHandler):
    """MAST sends on to a signed Amazon address that spells out port 443; Python would repeat it and break the signature"""
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return super().redirect_request(req, fp, code, msg, headers, newurl.replace('.amazonaws.com:443/', '.amazonaws.com/'))


OPEN = urllib.request.build_opener(Redirect).open


def get(url, a, b):
    """Bytes a to b (both included); goes on from where a broken connection stopped"""
    out, tries = bytearray(), 0
    while len(out) < b - a + 1:
        had = len(out)
        try:
            r = urllib.request.Request(url, headers={'Range': f'bytes={a + len(out)}-{b}'})
            with OPEN(r, timeout=30) as f:
                if f.status != 206:
                    raise ValueError('the server does not send parts of files')
                while True:
                    piece = f.read(1 << 20)
                    if not piece:
                        break
                    out += piece
        except urllib.error.HTTPError as e:
            if e.code == 404:
                raise
            tries += 1
        except OSError:
            tries += 1
        else:
            tries += len(out) == had
        if len(out) > had:
            tries = min(tries, 1)
        if tries > 6:
            raise IOError('the connection broke too many times')
        if tries and len(out) < b - a + 1:
            time.sleep(2 * tries)
    return bytes(out)


def size_of(url):
    with OPEN(urllib.request.Request(url, headers={'Range': 'bytes=0-0'}), timeout=30) as f:
        return int(f.headers['Content-Range'].split('/')[-1])


def card(key, value, comment=''):
    if isinstance(value, bool):
        v = ('T' if value else 'F').rjust(20)
    elif isinstance(value, int):
        v = str(value).rjust(20)
    elif isinstance(value, float):
        v = f'{value:.14E}'.rjust(20)
    else:
        v = ("'" + str(value).replace("'", "''").ljust(8) + "'").ljust(20)
    return (key.ljust(8) + '= ' + v + (' / ' + comment if comment else ''))[:80].ljust(80)


def header(tree, name, nx, ny, at):
    """at: where the image is described in the tree; its WCS and exposure time come before"""
    meta, p = tree[:at], name.split('_')
    w = meta[meta.rfind('\n    wcsinfo:'):]

    def num(key):
        return float(re.search(rf'\b{key}:\s*([-\d.eE+]+)', w)[1])
    m = re.search(r'rotation_matrix:\s*\n\s*- \[([-\d.eE+]+),\s*([-\d.eE+]+)\]\s*\n\s*- \[([-\d.eE+]+),\s*([-\d.eE+]+)\]', w)
    pc = [float(v) + 0.0 for v in m.groups()] if m else [1.0, 0.0, 0.0, 1.0]
    scale = num('pixel_scale_ref')
    cards = [card('SIMPLE', True, 'FITS standard'), card('BITPIX', -32, '32-bit float'), card('NAXIS', 2), card('NAXIS1', nx), card('NAXIS2', ny),
             card('TELESCOP', 'ROMAN'), card('INSTRUME', 'WFI'), card('FILTER', p[-1].upper()), card('OBS_ID', name), card('PROGRAM', int(name[1:6])),
             card('LEVEL', 3, 'calibration level'), card('CTYPE1', 'RA---TAN'), card('CTYPE2', 'DEC--TAN'), card('CRVAL1', num('ra_ref')),
             card('CRVAL2', num('dec_ref')), card('CRPIX1', num('x_ref') + 1), card('CRPIX2', num('y_ref') + 1), card('CDELT1', scale), card('CDELT2', scale),
             card('PC1_1', pc[0]), card('PC1_2', pc[1]), card('PC2_1', pc[2]), card('PC2_2', pc[3]), card('CUNIT1', 'deg'), card('CUNIT2', 'deg'),
             card('RADESYS', 'ICRS'), card('SKYCELL', p[3])]
    m = re.search(r'coadd_info:[^}]*?exposure_time:\s*([\d.]+)', meta)
    if m:
        cards.append(card('EXPTIME', float(m[1]), 's, coadd exposure time'))
    m = re.search(r"investigator_name:\s*'([^']*)'", meta)
    if m:
        cards.append(card('PI', m[1].encode('ascii', 'replace').decode()))
    cards += [card('ORIGIN', 'STScI / MAST (ASDF), image and header cut out'), card('CREDIT', 'NASA, STScI'), 'END'.ljust(80)]
    h = ''.join(cards)
    return h.ljust(math.ceil(len(h) / 2880) * 2880).encode('ascii')


def save(url):
    """-> name, bytes downloaded, size of the whole file (0, 0: it was there)"""
    name = url.split('/')[-1].replace('_coadd.asdf', '')
    out = name + '.fits'
    if os.path.exists(out):
        return name, 0, 0
    size = size_of(url)
    tail = get(url, max(0, size - 300000), size - 1)
    i = tail.rfind(b'#ASDF BLOCK INDEX')
    if i < 0:
        raise ValueError('no block index')
    blocks = [int(v) for v in re.findall(rb'^- (\d+)', tail[i:], re.M)]
    tree = get(url, 0, blocks[0] - 1).decode('utf-8', 'replace')
    m = re.search(r'\n  data: !core/ndarray-[\d.]+\s*\n?([\s\S]{0,400})', tree)
    if not m or not re.search(r'datatype:\s*float32', m[1]) or not re.search(r'byteorder:\s*little', m[1]):
        raise ValueError('no image of the expected kind')
    start = blocks[int(re.search(r'source:\s*(\d+)', m[1])[1])]
    ny, nx = (int(v) for v in re.search(r'shape:\s*\[(\d+),\s*(\d+)\]', m[1]).groups())
    b = get(url, start, start + 63)
    if b[:4] != b'\xd3BLK':
        raise ValueError('no block where the index says')
    first, packed = start + 6 + struct.unpack('>H', b[4:6])[0], b[10:14].strip(b'\0')
    used, raw = struct.unpack('>QQ', b[22:38])
    data = get(url, first, first + used - 1)
    if packed == b'lz4':
        parts, i = [], 0
        while i < len(data):
            n, k = struct.unpack('>I', data[i:i + 4])[0], struct.unpack('<I', data[i + 4:i + 8])[0]
            parts.append(decompress(data[i + 8:i + 4 + n], uncompressed_size=k))
            i += 4 + n
        data = b''.join(parts)
    elif packed:
        raise ValueError(f'compression {packed.decode()} is not supported')
    if len(data) != nx * ny * 4 or len(data) != raw:
        raise ValueError('the image is not whole')
    a = array.array('f', data)
    if sys.byteorder == 'little':
        a.byteswap()  # FITS is big endian
    with open(out + '.part', 'wb') as f:
        f.write(header(tree, name, nx, ny, m.start()))
        a.tofile(f)
        f.write(bytes(-len(data) % 2880))
    os.replace(out + '.part', out)
    return name, len(tail) + blocks[0] + used, size


def main():
    urls, t0 = FILES.split(), time.time()
    got = whole = 0
    failed = []
    print(f'{len(urls)} files')
    with ThreadPoolExecutor(AT_ONCE) as ex:
        jobs = {ex.submit(save, u): u for u in urls}
        for i, j in enumerate(as_completed(jobs), 1):
            try:
                name, n, size = j.result()
                got, whole = got + n, whole + size
                print(f'{i}/{len(urls)} {name}.fits ' + (f'({n / 1e6:.0f} MB of {size / 1e6:.0f})' if size else 'is here already'), flush=True)
            except Exception as e:
                failed.append(jobs[j])
                print(f'{i}/{len(urls)} FAILED {jobs[j].split("/")[-1]}: {e}', flush=True)
    print(f'{got / 1e6:.0f} MB downloaded instead of {whole / 1e6:.0f}, {(time.time() - t0) / 60:.1f} minutes')
    if failed:
        sys.exit(f'{len(failed)} failed: run it again to retry')


if __name__ == '__main__':
    main()
