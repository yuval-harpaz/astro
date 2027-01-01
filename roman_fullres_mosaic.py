"""
Quick mosaics of a folder of Roman level-3 tiles at full resolution, without cleaning, and fast color pictures from them.

    python roman_fullres_mosaic.py Ra5                       # once: full_<filter>.npy (every pixel), _b2 and _b4 (2 x 2, 4 x 4 averaged)
    from roman_fullres_mosaic import color
    color('Ra5')                                   # the whole field, 4 x 4 pixels averaged, f213 f106 f062 = red green blue
    color('Ra5', factor=1, func='asinh')           # other stretches: seconds
    color('Ra5', at=(315.661, 44.779, 1.5))        # 1.5' around a position, every pixel
    color('Ra5', filts=['f213', 'f184', 'f106', 'f062'])   # more filters: colors by wavelength

The visits are averaged with STScI's weights (levels taken off by the pipeline put back, less the visit's median). Memory: two
arrays of the mosaic for the filter being made, so it also works where roman_plot(size='max') has no room.
First row at the bottom (south), east left. The files are plain numpy: np.load(name, mmap_mode='r').
"""
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from glob import glob

import numpy as np

import roman_plot as rp
from roman_plot import cl, fits, WCS, DRIVE


def path_of(folder):
    return folder if os.path.isdir(folder) else os.path.join(DRIVE, folder)


def build(folder, out=None, workers=3):
    """out: another folder for the results (e.g. in memory, when the disk writes slowly)"""
    folder = path_of(folder)
    out = out or folder
    T = [rp.tile_info(p) for p in sorted(glob(os.path.join(folder, '*_coadd.asdf')))]
    assert len({t['region'] for t in T}) == 1, 'more than one sky projection: see roman_helix'
    X, Y = min(t['x0'] for t in T), min(t['y0'] for t in T)
    nx, ny = max(t['x0'] + t['nx'] for t in T) - X, max(t['y0'] + t['ny'] for t in T) - Y
    nx, ny = nx // 4 * 4, ny // 4 * 4
    t = T[0]
    head = dict(CTYPE1='RA---TAN', CTYPE2='DEC--TAN', CRVAL1=t['ref'][0], CRVAL2=t['ref'][1], CRPIX1=.5 - X, CRPIX2=.5 - Y,
                CDELT1=-t['scale'], CDELT2=t['scale'], CUNIT1='deg', CUNIT2='deg', RADESYS='ICRS')
    with open(os.path.join(out, 'full.json'), 'w') as f:
        json.dump({'header': head, 'nx': nx, 'ny': ny, 'filters': sorted({t['filt'] for t in T})}, f)

    def one(t):
        shape = t['ny'], t['nx']
        a, w = (np.array(rp.read_block(t['path'], t[k], shape), np.float32) for k in ('off', 'woff'))
        w[~((a > 0) & np.isfinite(w))] = 0
        a[w <= 0] = 0
        if t['levels'] and np.ptp(np.array(t['levels']) - mid[t['visit']]) > 0:
            idx, bits = rp.read_context(t)
            lev = dict(zip(t['images'], t['levels']))
            a += np.array([np.mean([lev[i] for i in b]) - mid[t['visit']] if b else 0 for b in bits], np.float32)[idx]
        a *= w
        return (a[:, ::-1], w[:, ::-1]) if t['flip'] else (a, w)
    for filt in sorted({t['filt'] for t in T}):
        t0, use = time.time(), [t for t in T if t['filt'] == filt]
        mid = {v: np.median([x for t in use if t['visit'] == v for x in t['levels'] or [0]]) for v in {t['visit'] for t in use}}
        s, q = np.zeros((ny, nx), np.float32), np.zeros((ny, nx), np.float32)
        for i in range(0, len(use), workers):  # not all at once in memory
            with ThreadPoolExecutor(workers) as ex:
                for t, (a, w) in zip(use[i:i + workers], ex.map(one, use[i:i + workers])):
                    at = np.s_[t['y0'] - Y:t['y0'] - Y + t['ny'], t['x0'] - X:t['x0'] - X + t['nx']]
                    h, k = s[at].shape
                    s[at] += a[:h, :k]
                    q[at] += w[:h, :k]
        for b in (1, 2, 4):
            if b > 1:
                s, q = (z.reshape(z.shape[0] // 2, 2, -1, 2).sum((1, 3)) for z in (s, q))
            with np.errstate(all='ignore'):
                np.save(os.path.join(out, f'full_{filt}{f"_b{b}" if b > 1 else ""}.npy'), np.where(q > 0, s / q, np.nan).astype(np.float32))
        print(f'{filt}: {len(use)} files, {nx} x {ny}, with data {(q > 0).mean():.1%}, {time.time() - t0:.0f} s', flush=True)


def color(folder, filts=('f213', 'f106', 'f062'), factor=2, func=None, at=None, block=None, lims=(0.03, 0.98), fill=True, blue=0.5, name=None):
    """A stretched picture from the files of build -> its path. factor: 1 to 4 or None (linear); func: None, 'log1', 'asinh' or a function;
    at: (ra, dec, width in arcmin); block: 1, 2 or 4 pixels averaged (default: 4 for the whole field, 1 with at). lims: quantiles,
    or a dict of them by filter. One filter: grey; three: red, green, blue as given; else colors by wavelength (filt05)."""
    from PIL import Image
    folder = path_of(folder)
    filts = [filts] if isinstance(filts, str) else list(filts)
    block = block or (1 if at else 4)
    with open(os.path.join(folder, 'full.json')) as f:
        info = json.load(f)
    cut = np.s_[:, :]
    if at:
        x, y = WCS(fits.Header(info['header'])).world_to_pixel_values(at[0], at[1])
        r = at[2] / 120 / info['header']['CDELT2'] / block
        x, y = x / block, y / block
        cut = np.s_[max(int(y - r), 0):int(y + r), max(int(x - r), 0):int(x + r)]
    layers = []
    for f in filts:
        a = np.array(np.load(os.path.join(folder, f'full_{f}{f"_b{block}" if block > 1 else ""}.npy'), mmap_mode='r')[cut])
        if fill:  # centers of bright stars
            a = cl.fill_gaps(a)[0]
        if func:
            a = {'log1': cl.log1, 'log': cl.log1, 'asinh': cl.asinh}.get(func, func)(a) if isinstance(func, str) else func(a)
        layers.append(np.nan_to_num(cl.level_adjust(a, factor=factor, lims=list(lims[f] if isinstance(lims, dict) else lims))).astype(np.float32))
    if len(filts) == 1:
        rgb = np.repeat(layers[0][..., None], 3, 2)
    elif len(filts) == 3:
        rgb = np.stack(layers, -1)
    else:
        rgb = sum(a[..., None] * np.asarray(c, np.float32) for a, c in zip(layers, cl.colors_by_filt([int(f[1:]) for f in filts], blue)))
        rgb = np.clip(cl.blc_image(rgb / rgb.max()), 0, 1)
    fn = func if isinstance(func, str) else getattr(func, '__name__', '') if func else ''
    name = name or '_'.join(x for x in ('color', '-'.join(filts), fn, f'fac{factor}', f'{at[2]:g}arcmin' if at else '', f'b{block}') if x) + '.jpg'
    path = os.path.join(folder, name)
    Image.fromarray((rgb[::-1] * 255).round().astype(np.uint8)).save(path, quality=95)
    print(f'{path} {rgb.shape[1]} x {rgb.shape[0]}')
    return path


if __name__ == '__main__':
    build(*sys.argv[1:3])
