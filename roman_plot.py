"""
Mosaics of Roman (WFI) level-3 tiles on disk, like auto_plot (astro_utils.py) with Color Lab's stretch (docs/color_lab.py).

    from roman_plot import roman_plot
    roman_plot('antennae')                                    # every tile of the folder's filter, orange as the previews
    roman_plot('antennae', func='log1', adj_args={'factor': 1}, cmap='gray', plot=True)   # fast: from the pkl

The tiles are averaged down while they are read, one block of pixels per mosaic pixel, so the RAM depends on the size of
the mosaic (max_mp), not on the number of tiles: about 0.3 GB for each tile being read (workers of them at a time).
"""
import math
import os
import pickle
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from glob import glob

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'docs'))
import color_lab as cl  # noqa: E402

DRIVE = '/media/yuval/PNY/Roman/'
SCREENS = 4 * 1920 * 1080 / 1e6  # default size of a mosaic in megapixels: 4 full HD screens (one 4K screen)
NAME = re.compile(r'(r\d{5})_p_(v\d+)_(\w{6})x(\d+)y(\d+)_(f\d{3}|prism|grism)', re.I)
CMAPS = {'orange': 'afmhot', 'grey': 'gray'}  # afmhot: the colors of STScI's preview images
PKL_VERSION = 1


def parse_name(path):
    """-> dict visit, region, cell, filt of a level-3 file name, or None"""
    m = NAME.match(os.path.basename(path))
    return m and {'visit': m[2], 'region': m[3], 'cell': f'{m[3]}x{m[4]}y{m[5]}', 'filt': m[6].lower()}


# ---------- reading ----------
def read_tree(path):
    """-> (tree text, offsets of the binary blocks). Raises ValueError for an incomplete file."""
    size = os.path.getsize(path)
    with open(path, 'rb') as f:
        if f.read(5) != b'#ASDF':
            raise ValueError('not an ASDF file')
        f.seek(max(0, size - 300000))
        tail = f.read()
        i = tail.rfind(b'#ASDF BLOCK INDEX')
        if i < 0:
            raise ValueError('incomplete file (no block index at its end)')
        offs = [int(v) for v in re.findall(rb'^- (\d+)', tail[i:], re.M)]
        f.seek(0)
        return f.read(offs[0]).decode('utf-8', 'replace'), offs


def read_block(path, off, shape):
    """One float32 array of the file, whole, unpacked."""
    with open(path, 'rb') as f:
        f.seek(off)
        h = f.read(64)
        if h[:4] != b'\xd3BLK':
            raise ValueError('bad block')
        hs, comp = int.from_bytes(h[4:6], 'big'), h[10:14].rstrip(b'\0').decode()
        used, raw = int.from_bytes(h[22:30], 'big'), int.from_bytes(h[30:38], 'big')
        f.seek(off + 6 + hs)
        blk = f.read(used)
    if comp == 'lz4':
        blk = cl._lz4_chunks(memoryview(blk), raw)
    elif comp:
        raise ValueError(f'compression {comp} not supported')
    return np.frombuffer(blk, '<f4', shape[0] * shape[1]).reshape(shape)


def tile_info(path):
    """Place and layout of a tile, without its pixels. x0, y0: its first pixel on the grid of its projection region (whole
    pixels from the reference point, east left), the same for all tiles and filters of the region."""
    tree, offs = read_tree(path)
    src, ny, nx = cl.roman_layout(tree)
    hdr = fits.Header.fromstring(cl.roman_header(tree, ny, nx))
    m = re.search(r'\n  weight: !core/ndarray-[\d.]+\s*\n    source: (\d+)\n    datatype: float32\n    byteorder: little', tree)
    flip = hdr['PC1_1'] > 0  # pipeline 1.0.3: x runs east; 1.2.0: west
    xr = nx + 1 - hdr['CRPIX1'] if flip else hdr['CRPIX1']
    d = parse_name(path)
    d.update(path=path, ny=ny, nx=nx, off=offs[src], woff=offs[int(m[1])] if m else None, flip=flip, scale=hdr['CDELT2'],
             ref=(hdr['CRVAL1'], hdr['CRVAL2']), x0=round(0.5 - xr), y0=round(0.5 - hdr['CRPIX2']), exptime=hdr.get('EXPTIME'))
    return d


def bin_sum(a, x0, y0, f):
    """Sums of f x f blocks whose borders are at multiples of f on the region's grid (a starts at x0, y0)."""
    ny, nx = a.shape
    r = np.arange(ny) + y0
    c = np.arange(nx) + x0
    rows = np.flatnonzero(np.r_[True, r[1:] // f != r[:-1] // f])
    cols = np.flatnonzero(np.r_[True, c[1:] // f != c[:-1] // f])
    return np.add.reduceat(np.add.reduceat(a, rows, axis=0), cols, axis=1)


def read_tile(t, f):
    """-> weighted sum and sum of weights of the tile's blocks (block = f x f pixels), float32"""
    data = read_block(t['path'], t['off'], (t['ny'], t['nx']))
    ok = data > 0  # empty (0, NaN) and bad pixels (isolated negative values; the sky is > 0), as in Color Lab
    w = np.where(ok, read_block(t['path'], t['woff'], data.shape), 0) if t['woff'] else ok.astype(np.float32)
    w = np.where(np.isfinite(w), w, 0).astype(np.float32)
    s = np.where(w > 0, data, 0) * w
    if t['flip']:
        s, w = s[:, ::-1], w[:, ::-1]
    return bin_sum(s, t['x0'], t['y0'], f), bin_sum(w, t['x0'], t['y0'], f)


# ---------- background level of each file ----------
def gap(a, b, faint=0.5, least=300):
    """Difference of the background of two overlapping files (their (sum, weight, x, y)): the median of a - b over the
    blocks well exposed in both and faint, leaving out outliers. Faint: the lower part (faint) of the MEAN of the two; choosing
    by one of them would favour its low noise. -> (gap, scatter, number of blocks) or None"""
    (sa, wa, xa, ya), (sb, wb, xb, yb) = a, b
    x0, x1 = max(xa, xb), min(xa + sa.shape[1], xb + sb.shape[1])
    y0, y1 = max(ya, yb), min(ya + sa.shape[0], yb + sb.shape[0])
    if x1 <= x0 or y1 <= y0:
        return None
    ia, ib = np.s_[y0 - ya:y1 - ya, x0 - xa:x1 - xa], np.s_[y0 - yb:y1 - yb, x0 - xb:x1 - xb]
    ok = (wa[ia] > 0.2 * np.median(wa[wa > 0])) & (wb[ib] > 0.2 * np.median(wb[wb > 0]))  # not the thin edges
    if ok.sum() < least:
        return None
    va, vb = sa[ia][ok] / wa[ia][ok], sb[ib][ok] / wb[ib][ok]
    mean = (va + vb) / 2
    d = (va - vb)[mean <= np.quantile(mean, faint)]
    for _ in range(5):
        med = np.median(d)
        mad = 1.4826 * np.median(np.abs(d - med))
        d = d[np.abs(d - med) <= 3 * mad]
    return float(np.median(d)), float(mad), len(d)


def offsets(tiles, parts):
    """An offset for each file, to subtract, so that the files agree where they overlap: least squares over all pairs.
    Neighbours of one visit share the same exposures, so their gap is exact; two visits differ by a pattern of detectors
    too, so their gap counts less. The offsets are kept small and their mean is 0: the level of the sky stays."""
    rows, rhs, n = [], [], len(tiles)
    for i in range(n):
        for j in range(i):
            g = gap(parts[i], parts[j])
            if g:
                r = np.zeros(n)
                e = 0.0005 if tiles[i]['visit'] == tiles[j]['visit'] else 0.005
                r[i], r[j] = 1 / e, -1 / e
                rows.append(r)
                rhs.append(g[0] / e)
    if not rows:
        return np.zeros(n)
    rows, rhs = np.vstack(rows + [np.eye(n) / 0.02]), np.r_[rhs, np.zeros(n)]
    o = np.linalg.lstsq(rows, rhs, rcond=None)[0]
    return o - o.mean()


# ---------- mosaic ----------
def make_mosaic(paths, max_mp=SCREENS, block=None, workers=2):
    """One filter's tiles of one projection region -> dict: data (background matched), raw (not matched), weight (float32,
    north up in FITS order, east left), header (WCS text), files, offsets. block: pixels averaged in x and y; None: the
    least that fits in max_mp. Mosaics with the same block have pixels at the same places, whatever the tiles or filter."""
    tiles = [tile_info(p) for p in paths]
    x0, y0 = min(t['x0'] for t in tiles), min(t['y0'] for t in tiles)
    nx = max(t['x0'] + t['nx'] for t in tiles) - x0
    ny = max(t['y0'] + t['ny'] for t in tiles) - y0
    f = int(block or max(1, math.ceil(math.sqrt(nx * ny / 1e6 / max_mp))))
    X, Y = x0 // f, y0 // f
    NX, NY = (x0 + nx - 1) // f - X + 1, (y0 + ny - 1) // f - Y + 1
    print(f'{len(tiles)} files, {nx} x {ny} pixels averaged by {f} -> {NX} x {NY} ({NX * NY / 1e6:.1f} MP)')
    parts = []
    with ThreadPoolExecutor(workers) as ex:
        for i, (t, (s, w)) in enumerate(zip(tiles, ex.map(lambda t: read_tile(t, f), tiles)), 1):
            parts.append((s, w, t['x0'] // f - X, t['y0'] // f - Y))
            print(f"  {i}/{len(tiles)} {t['cell']} visit {t['visit']}", flush=True)
    off = offsets(tiles, parts)
    raw, data, weight = (np.zeros((NY, NX), np.float32) for _ in range(3))
    for (s, w, x, y), o in zip(parts, off):
        at = np.s_[y:y + s.shape[0], x:x + s.shape[1]]
        raw[at] += s
        data[at] += s - np.float32(o) * w
        weight[at] += w
    for a in (raw, data):
        a[weight > 0] /= weight[weight > 0]
        a[weight <= 0] = np.nan
    w = WCS(naxis=2)
    w.wcs.ctype = ['RA---TAN', 'DEC--TAN']
    w.wcs.crval = tiles[0]['ref']
    # block i covers the pixels (X + i) f ... (X + i) f + f - 1 of the region's grid; its reference point is at -0.5
    w.wcs.crpix = [(-0.5 - (f - 1) / 2) / f - X + 1, (-0.5 - (f - 1) / 2) / f - Y + 1]
    w.wcs.cdelt = [-tiles[0]['scale'] * f, tiles[0]['scale'] * f]
    hdr = w.to_header()
    hdr['FILTER'] = tiles[0]['filt'].upper()
    return {'data': data, 'raw': raw, 'weight': weight, 'header': hdr.tostring(), 'filt': tiles[0]['filt'], 'block': f,
            'offsets': {os.path.basename(p): float(o) for p, o in zip(paths, off)}}


def load(folder, filt=None, exp='*_coadd.asdf', region=None, max_mp=SCREENS, block=None, pkl=True, workers=2):
    """The mosaic of a folder's tiles: from its pkl if that was made of the same files at the same size, else made (and
    saved as roman_<filter>.pkl). See roman_plot for the arguments."""
    paths = [p for p in sorted(glob(os.path.join(folder, exp))) if parse_name(p)]
    have = sorted({parse_name(p)['filt'] for p in paths})
    if filt is None and len(have) > 1:
        raise ValueError(f'the folder has {", ".join(have)}: choose one with filt')
    filt = (filt or (have[0] if have else '')).lower()
    paths = [p for p in paths if parse_name(p)['filt'] == filt]
    name = pkl if isinstance(pkl, str) else f'roman_{filt or "*"}.pkl'
    name = os.path.join(folder, name)
    if not paths:  # the tiles are gone: the pkl is enough
        old = sorted(glob(name)) if pkl else []
        if len(old) != 1:
            raise FileNotFoundError(f'no {filt} tiles ({exp}) in {folder}')
        print(f'no tiles in the folder, using {old[0]}')
        with open(old[0], 'rb') as f:
            return pickle.load(f)
    regions = [parse_name(p)['region'] for p in paths]
    region = region or max(sorted(set(regions)), key=regions.count)
    if len(set(regions)) > 1:
        print(f'tiles on {len(set(regions))} sky projections, only {region} is used ({regions.count(region)} of {len(paths)} files)')
    paths = [p for p, r in zip(paths, regions) if r == region]
    good = []
    for p in paths:
        try:
            read_tree(p)
            good.append(p)
        except ValueError as e:
            print(f'left out: {os.path.basename(p)}: {e}')
    if not good:
        raise ValueError('no complete tiles')
    key = {'version': PKL_VERSION, 'files': [(os.path.basename(p), os.path.getsize(p)) for p in good],
           'size': ('block', block) if block else ('mp', max_mp)}
    if pkl and os.path.isfile(name):
        with open(name, 'rb') as f:
            m = pickle.load(f)
        if m['key'] == key:
            print(f'read {name}')
            return m
        print(f'{name} was made of other files or at another size: making it again')
    m = make_mosaic(good, max_mp, block, workers)
    m['key'] = key
    if pkl:
        with open(name + '.part', 'wb') as f:
            pickle.dump(m, f, protocol=4)
        os.replace(name + '.part', name)
        print(f'saved {name}')
    return m


def roman_plot(folder, filt=None, func=None, adj_args={'factor': 2}, cmap='orange', png=None, plot=False, pkl=True,
               match=True, crop=False, max_mp=SCREENS, block=None, exp='*_coadd.asdf', region=None, workers=2):
    """
    Mosaic of the level-3 tiles of one filter in a folder, stretched as in Color Lab.
    Parameters
    ----------
    folder: str
        path, or name inside /media/yuval/PNY/Roman/
    filt: str | None
        e.g. 'f062'. Needed only when the folder has tiles of more than one filter.
    func: None | 'log1' | 'asinh' | callable
        applied to the data before level_adjust
    adj_args: dict
        for Color Lab's level_adjust: factor (1 to 4, or None: linear), lims (lowest and highest quantile, [0.03, 0.98])
    cmap: str
        'orange' (as the preview images), 'gray', or any matplotlib colormap
    png: None | str | False
        file name, jpg or png; None: a name made of the filter, func, factor and cmap; False: not saved
    plot: bool
        show it
    pkl: bool | str
        True (default): keep the mosaic, before func and level_adjust, in roman_<filter>.pkl in the folder and use it next
        time. It is made again when the tiles or the size changed. str: another file name
    match: bool
        True (default): the background of the files matched where they overlap. Both ways are in the pkl.
    crop: False | str
        'y1=<v>; y2=<v>; x1=<v>; x2=<v>' in mosaic pixels as shown by plot=True (y up); the stretch is of the cropped part
    max_mp: float
        size of the mosaic in megapixels at most (8.3: 3840 x 2160); block: or how many pixels to average, e.g. 4
    exp, region: which files, and which sky projection (the 180m18 of 180m18x44y37) if there is more than one
    workers: int
        tiles read at the same time, about 0.4 GB of RAM each
    Returns
    -------
    rgb: np.ndarray (ny, nx, 3) uint8, first row at the bottom (origin='lower')
    """
    import matplotlib.pyplot as plt
    if not os.path.isdir(folder):
        folder = os.path.join(DRIVE, folder)
    if not os.path.isdir(folder):
        raise FileNotFoundError(f'cannot find {folder}')
    m = load(folder, filt, exp, region, max_mp, block, pkl, workers)
    img = m['data' if match else 'raw'].copy()
    if crop:
        c = {k: int(v) for k, v in re.findall(r'([xy][12])\s*=\s*(\d+)', crop)}
        img = img[c['y1']:c['y2'], c['x1']:c['x2']].copy()
    fname = func if isinstance(func, str) else getattr(func, '__name__', 'func') if func else ''
    if isinstance(func, str):
        func = {'log1': cl.log1, 'log': cl.log1, 'asinh': cl.asinh}[func]
    if func:
        img = func(img)
    img = np.nan_to_num(cl.level_adjust(img, **adj_args))
    rgb = (plt.get_cmap(CMAPS.get(cmap, cmap))(img)[..., :3] * 255).round().astype(np.uint8)
    if png is None:
        bits = [f"roman_{m['filt']}", fname, f"fac{adj_args.get('factor', 4)}", cmap, '' if match else 'nomatch', 'crop' if crop else '']
        png = '_'.join(b for b in bits if b) + '.jpg'
    if png:
        path = png if os.path.dirname(png) else os.path.join(folder, png)
        kw = {'pil_kwargs': {'quality': 95}} if path.lower().endswith(('jpg', 'jpeg')) else {}
        plt.imsave(path, rgb, origin='lower', **kw)
        print(f'saved {path}')
    if plot:
        plt.figure()
        plt.imshow(rgb, origin='lower')
        plt.show()
    return rgb
