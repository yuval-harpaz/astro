"""
Mosaics of Roman (WFI) level-3 tiles on disk, like auto_plot (astro_utils.py) with Color Lab's stretch (docs/color_lab.py).

    from roman_plot import roman_plot
    roman_plot('antennae', plot=True)                         # color (filt05) of all the filters in the folder
    roman_plot('antennae', func='log1', blue=0, plot=True)    # fast: from the pkls
    roman_plot('antennae', 'f062')                            # one filter, orange as the previews
    roman_plot('M51', exp='*x50y71*', plot=True)              # one tile
    roman_plot('M51', exp='*x50y71*', size='bsky')            # the largest picture Bluesky takes
    roman_plot('M51', match='gradient', plot=True)            # detector steps taken off, for faint light
    roman_plot('M51', labels=True)                            # with the names of the NGC, IC and Messier objects

The tiles are averaged down while they are read, one block of pixels per mosaic pixel, so the RAM depends on the size of
the mosaic (max_mp), not on the number of tiles: about 0.5 GB for each tile being read (workers of them at a time).
"""
import math
import os
import pickle
import re
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor
from glob import glob

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from scipy import ndimage

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'docs'))
import color_lab as cl  # noqa: E402

DRIVE = '/media/yuval/PNY/Roman/'
SCREENS = 4 * 1920 * 1080 / 1e6  # default size of a mosaic in megapixels: 4 full HD screens (one 4K screen)
BSKY_SIDE, BSKY_BYTES = 4000, 1_950_000  # Bluesky (since April 2026): 4000 x 4000 pixels, 2 MB
NAME = re.compile(r'(r\d{5})_p_(v\d+)_(\w{6})x(\d+)y(\d+)_(f\d{3}|prism|grism)', re.I)
CMAPS = {'orange': 'afmhot', 'grey': 'gray'}  # afmhot: the colors of STScI's preview images
PKL_VERSION = 4
CELL = 32  # pixels: the background is measured in blocks of this size


def parse_name(path):
    """-> dict visit, region, cell, filt of a level-3 file name, or None"""
    m = NAME.match(os.path.basename(path))
    return m and {'visit': m[2], 'region': m[3], 'cell': f'{m[3]}x{m[4]}y{m[5]}', 'filt': m[6].lower()}


def exp_tag(exp):
    """What a choice of files adds to the names of the pkl and the picture, so that they do not replace those of the whole
    folder: '*x50y71*' -> '_x50y71', all the files -> ''"""
    s = re.sub(r'(_coadd)?\.asdf$', '', exp)
    s = re.sub(r'[^\w-]+', '_', s).strip('_')
    return s and '_' + s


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


def read_block(path, off, shape, dtype='<f4'):
    """One array of the file, whole, unpacked."""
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
    return np.frombuffer(blk, dtype, int(np.prod(shape))).reshape(shape)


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
    d['images'], d['levels'], d['coff'], d['cshape'] = image_info(tree, offs)
    return d


def image_info(tree, offs):
    """The detector images averaged in a tile: names, the sky level STScI took off each (found separately for every tile: the
    reason why neighbour tiles differ), and where the context array is (bit i of a pixel: image i is in it).
    Four times None if the file does not tell."""
    i = re.search(r'\n *individual_image_meta:', tree)
    c = re.search(r'\n  context: !core/ndarray-[\d.]+\s*\n    source: (\d+)\n    datatype: uint32\n    byteorder: little\n'
                  r'    shape: \[(\d+), (\d+), (\d+)\]', tree)
    if not i or not c:
        return None, None, None, None
    t = tree[i.start():]
    b = re.search(r'\n( *)background:.*?(?=\n\1\w)', t, re.S)
    lev = b and re.search(r'colnames: \[level\b.*?data: \[([^\]]*)\]', b[0], re.S)
    names = re.search(r'\[((?:\s*r\d+_\d+_wfi\d+_\w+_cal\.asdf,?\s*)+)\]', t)
    if not lev or not names:
        return None, None, None, None
    names = [x.strip() for x in names[1].split(',') if x.strip()]
    lev = [float(x) for x in lev[1].split(',')]
    if len(names) != len(lev):
        return None, None, None, None
    return names, lev, offs[int(c[1])], tuple(int(v) for v in c.groups()[1:])


def bin_sum(a, x0, y0, f):
    """Sums of f x f blocks whose borders are at multiples of f on the region's grid (a starts at x0, y0)."""
    ny, nx = a.shape
    r = np.arange(ny) + y0
    c = np.arange(nx) + x0
    rows = np.flatnonzero(np.r_[True, r[1:] // f != r[:-1] // f])
    cols = np.flatnonzero(np.r_[True, c[1:] // f != c[:-1] // f])
    return np.add.reduceat(np.add.reduceat(a, rows, axis=0), cols, axis=1)


def read_context(t):
    """-> (index array: which combination of images is in each pixel, 0 = none; the combinations as tuples of images)"""
    c = read_block(t['path'], t['coff'], t['cshape'], '<u4')
    idx, bits = np.zeros(c.shape[1:], np.int32), [()]
    for z, plane in enumerate(c):  # a plane for every 32 images
        both = idx.astype(np.int64) << 32 | plane
        flat = both.ravel()
        u = np.unique(flat[np.r_[True, flat[1:] != flat[:-1]]])
        idx = np.searchsorted(u, both).astype(np.int32)
        bits = [bits[int(k) >> 32] + tuple(t['images'][32 * z + b] for b in range(32) if int(k) >> b & 1) for k in u]
    return idx, bits


def sky_blocks(d, idx, bits, t):
    """The faint level in blocks of CELL pixels at fixed places of the region's grid: the median of the means of 8 x 8 pixels, so
    stars and noise matter little, with the pipeline's levels put back; only blocks of one combination of images.
    -> level, combination (index in bits, -1: none), x, y of the first block"""
    n, y, x = CELL // 8, -t['y0'] % CELL, -t['x0'] % CELL
    ny, nx = (t['ny'] - y) // CELL, (t['nx'] - x) // CELL
    cut = np.s_[y:y + ny * CELL, x:x + nx * CELL]
    q = np.where(d[cut] > 0, d[cut], np.nan).reshape(ny * n, 8, nx * n, 8).mean((1, 3))
    q = np.sort(q.reshape(ny, n, nx, n).transpose(0, 2, 1, 3).reshape(ny, nx, n * n), -1)  # NaN last
    good = np.isfinite(q).sum(-1)
    m = np.where(good >= 0.75 * n * n, np.take_along_axis(q, np.maximum(good // 2, 0)[..., None].clip(0, n * n - 1), -1)[..., 0], np.nan)
    c = idx[cut].reshape(ny, CELL, nx, CELL)
    k = c[:, CELL // 2, :, CELL // 2]
    k = np.where((c == k[:, None, :, None]).mean((1, 3)) > 0.9, k, 0)
    lev = dict(zip(t['images'], t['levels']))
    m = m + np.array([np.mean([lev[i] for i in b]) if b else np.nan for b in bits])[k]
    k = np.where(np.isfinite(m), k, -1)
    return m, k, (t['x0'] + x) // CELL, (t['y0'] + y) // CELL


def read_tile(t, f, detectors=False):
    """-> weighted sum and sum of weights of the tile's blocks (block = f x f pixels), float32. detectors: also what the matching
    by detector needs: (combinations, [(combination, y, x, its share of the weights)], sky_blocks), else None"""
    shape = (t['ny'], t['nx'])
    data = read_block(t['path'], t['off'], shape)
    ok = data > 0  # empty (0, NaN) and bad pixels (isolated negative values; the sky is > 0), as in Color Lab
    w = np.where(ok, read_block(t['path'], t['woff'], shape), 0) if t['woff'] else ok.astype(np.float32)
    w = np.where(np.isfinite(w), w, 0).astype(np.float32)
    if t['flip']:
        data, w = data[:, ::-1], w[:, ::-1]
    sw = bin_sum(w, t['x0'], t['y0'], f)
    det = None
    if detectors:
        idx, bits = read_context(t)
        if t['flip']:
            idx = idx[:, ::-1]
        shares = []
        where = ndimage.find_objects(idx + 1, max_label=len(bits))  # only the part of the tile with the combination: there may be hundreds
        for k in range(1 if not bits[0] else 0, len(bits)):
            if where[k] is None:
                continue
            sy, sx = where[k]
            y, x = t['y0'] + sy.start, t['x0'] + sx.start
            b = bin_sum(np.where(idx[sy, sx] == k, w[sy, sx], 0), x, y, f)
            ys, xs = np.flatnonzero(b.any(1)), np.flatnonzero(b.any(0))
            if len(ys):
                shares.append((k, ys[0] + y // f - t['y0'] // f, xs[0] + x // f - t['x0'] // f, b[ys[0]:ys[-1] + 1, xs[0]:xs[-1] + 1].copy()))
        det = bits, shares, sky_blocks(data, idx, bits, t)
    return bin_sum(np.where(w > 0, data, 0) * w, t['x0'], t['y0'], f), sw, det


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


# ---------- background of each detector image ----------
class Planes:
    """A plane (level + tilt in x and y) for each detector image, so that the sky agrees between images; least squares of:
    - two visits of the same sky: the median difference of the faint blocks, in every square of SQ blocks
    - the two sides of an edge in one visit: the difference of a low percentile (LOW) of the blocks on each side in the square.
      A star or galaxy on one side only barely moves a low percentile
    All at once, so no image is matched to one neighbour at the cost of another; squares that disagree count less. Tilts are
    near those of the other images of the visit (LEVEL, TILT: across an image): in the Antennae all detectors of a visit
    brighten to the same side, and free tilts added up to false gradients. Compared in the mosaic of all visits too (EDGE)."""
    SQ, LOW, LEVEL, TILT, WIDTH = 16, 12, 0.003, 0.003, 128
    FREE, EDGE = 0.1, 0.001

    def __init__(self, tiles, dets):
        self.images = sorted({i for d in dets for b in d[0] for i in b})
        self.n = len(self.images)
        self.visit = {i: t['visit'] for t in tiles for i in t['images']}
        num = {k: i for i, k in enumerate(self.images)}
        x0, y0 = min(d[2][2] for d in dets), min(d[2][3] for d in dets)
        nx = max(d[2][2] + d[2][0].shape[1] for d in dets) - x0
        ny = max(d[2][3] + d[2][0].shape[0] for d in dets) - y0
        self.x0, self.y0, self.combos, ids, vis = x0, y0, [], {}, {}
        for t, (bits, _, (m, k, x, y)) in zip(tiles, dets):  # tiles of one visit agree once the pipeline's levels are back
            M, K = vis.setdefault(t['visit'], (np.full((ny, nx), np.nan), np.full((ny, nx), -1)))
            at = np.s_[y - y0:y - y0 + m.shape[0], x - x0:x - x0 + m.shape[1]]
            for j in np.unique(k[k >= 0]):
                c = tuple(sorted(num[i] for i in bits[j]))
                if c not in ids:
                    ids[c] = len(self.combos)
                    self.combos.append(c)
                M[at][k == j], K[at][k == j] = m[k == j], ids[c]
        self.cx, self.cy = np.zeros(self.n), np.zeros(self.n)
        pos = [[] for _ in range(self.n)]
        for M, K in vis.values():
            for j in np.unique(K[K >= 0]):
                p = np.argwhere(K == j)
                for i in self.combos[j]:
                    pos[i].append(p)
        for i, p in enumerate(pos):
            if p:
                self.cy[i], self.cx[i] = np.concatenate(p).mean(0)
        vis = list(vis.values())
        both = None
        if len(vis) > 1:  # all visits averaged, as in the mosaic: edges where one ends and another goes on
            M, K, num = np.zeros((ny, nx)), np.full((ny, nx), -1), np.zeros((ny, nx))
            size = np.array([len(c) for c in self.combos] + [0])
            now = np.full((ny, nx), -1)
            for m, k in vis:
                M += np.where(k >= 0, m, 0) * size[k]
                num += size[k]
                pair = now.astype(np.int64) * 2 ** 32 + k
                for p in np.unique(pair[k >= 0]):
                    q = (pair == p) & (k >= 0)
                    a, b = now[q][0], k[q][0]
                    c = tuple(sorted((self.combos[a] if a >= 0 else ()) + self.combos[b]))
                    if c not in ids:
                        ids[c] = len(self.combos)
                        self.combos.append(c)
                    K[q] = ids[c]
                now = K.copy()
            both = np.where(num > 0, M / np.maximum(num, 1), np.nan), K
        self.solve(*self.equations(vis, both, ny, nx))

    def row(self, c, x, y):
        r = np.zeros((3, self.n))
        for i in c:
            r[:, i] = 1, (x - self.cx[i]) / self.WIDTH, (y - self.cy[i]) / self.WIDTH
        return r.ravel() / len(c)

    def equations(self, vis, both, ny, nx):
        allv = np.concatenate([M[K >= 0] for M, K in vis])
        lim, faint = np.quantile(allv, 0.7), np.quantile(allv, 0.9)
        rows, rhs, w = [], [], []
        for y in range(0, ny, self.SQ):
            for x in range(0, nx, self.SQ):
                sq = [(M[y:y + self.SQ, x:x + self.SQ], K[y:y + self.SQ, x:x + self.SQ]) for M, K in vis + ([both] if both else [])]
                for a, (M, K) in enumerate(sq):
                    side = []
                    for k in np.unique(K[K >= 0]):
                        q = K == k
                        if q.sum() >= 40:
                            v = np.percentile(M[q], self.LOW)
                            if v < lim:
                                p = np.argwhere(q).mean(0)
                                side.append((v, self.row(self.combos[k], x + p[1], y + p[0])))
                    for i in range(len(side)):
                        for j in range(i):
                            rows.append(side[i][1] - side[j][1])
                            rhs.append(side[i][0] - side[j][0])
                            w.append(1 / self.EDGE)
                    for M2, K2 in sq[:a] if a < len(vis) else []:
                        mean = (M + M2) / 2
                        with np.errstate(invalid='ignore'):
                            ok = (K >= 0) & (K2 >= 0) & (mean < faint)
                        for k, k2 in set(zip(K[ok], K2[ok])):
                            q = ok & (K == k) & (K2 == k2)
                            if q.sum() < 30:
                                continue
                            q &= mean <= np.median(mean[q])
                            p = np.argwhere(q).mean(0)
                            rows.append(self.row(self.combos[k], x + p[1], y + p[0]) - self.row(self.combos[k2], x + p[1], y + p[0]))
                            rhs.append(np.median((M - M2)[q]))
                            w.append(1 / 0.0015)
        return np.array(rows).reshape(-1, 3 * self.n), np.array(rhs), np.array(w)

    def solve(self, A, b, w):
        n = self.n
        v = [self.visit[i] for i in self.images]
        same = np.array([[a == b for a in v] for b in v], float)
        near0 = np.zeros((3 * n, 3 * n))
        own = np.eye(n) - same / same.sum(1)  # each image near the mean of its visit
        for i, e in enumerate((self.LEVEL, self.TILT, self.TILT)):
            near0[i * n:(i + 1) * n, i * n:(i + 1) * n] = own / e
        near0 = np.vstack([near0, np.eye(3 * n) / self.FREE])
        u = np.ones(len(b))
        self.par = np.zeros(3 * n)
        for _ in range(12 if len(b) else 0):
            k = w * u
            self.par = np.linalg.lstsq(np.vstack([A * k[:, None], near0]), np.r_[b * k, np.zeros(6 * n)], rcond=None)[0]
            r = np.abs(b - A @ self.par) * w
            s = max(1.4826 * np.median(r), 0.3)
            u = np.sqrt(np.minimum(1, 1.5 * s / np.maximum(r, 1e-9)))
        self.par[:n] -= self.par[:n].mean()
        self.before, self.after = [float(1.4826 * np.median(np.abs(v))) if len(b) else 0.0 for v in (b, b - A @ self.par)]

    def at(self, images, x, y):
        """What to subtract where these images are averaged; x, y: pixels on the region's grid (arrays)"""
        num = [self.images.index(i) for i in images]
        x, y = (x + 0.5) / CELL - 0.5 - self.x0, (y + 0.5) / CELL - 0.5 - self.y0
        c, gx, gy = self.par.reshape(3, -1)
        return sum(c[i] + gx[i] * (x - self.cx[i]) / self.WIDTH + gy[i] * (y - self.cy[i]) / self.WIDTH for i in num) / len(num)


# ---------- lowest visit and flat sky ----------
def sky_surface(a, deg=3, high=0.004, b=32):
    """A smooth surface (polynomial of degree deg) through the sky of a mosaic, and the objects left out of the fit: blocks of
    b x b pixels that stand out over their surroundings by high. -> surface, objects (bool, by block); None, None if too little sky"""
    ny, nx = a.shape[0] // b, a.shape[1] // b
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)  # empty blocks
        q = np.nanpercentile(a[:ny * b, :nx * b].reshape(ny, b, nx, b).transpose(0, 2, 1, 3).reshape(ny, nx, b * b), 25, axis=-1)
    good = np.isfinite(q)
    if good.sum() < 100:
        return None, None
    fill = np.where(good, q, np.nanmedian(q))
    obj = ndimage.maximum_filter(fill - ndimage.gaussian_filter(ndimage.percentile_filter(fill, 25, size=31), 8) > high, 3)
    ok = good & ~obj
    if ok.sum() < 100:
        return None, None
    ij = [(i, j) for i in range(deg + 1) for j in range(deg + 1 - i)]
    y, x = np.mgrid[:ny, :nx]
    y, x = (y + 0.5) * b / a.shape[0] * 2 - 1, (x + 0.5) * b / a.shape[1] * 2 - 1
    A = np.stack([x ** i * y ** j for i, j in ij], -1)[ok]
    u = np.ones(len(A))
    for _ in range(20):
        c = np.linalg.lstsq(A * u[:, None], q[ok] * u, rcond=None)[0]
        d = np.abs(q[ok] - A @ c)
        u = np.sqrt(np.minimum(1, 1.5 * 1.4826 * np.median(d) / np.maximum(d, 1e-9)))
    y, x = np.linspace(-1, 1, a.shape[0])[:, None], np.linspace(-1, 1, a.shape[1])[None]
    return sum(k * x ** i * y ** j for k, (i, j) in zip(c, ij)).astype(np.float32), obj


def lowest(visits, keep=0, t0=0.002, t1=0.005):
    """Visits ([sum, weight]) joined: their mean, but where they differ (smoothed: more than t0 to t1) the lowest one. The
    lowest of every single pixel would follow the noise: darker wherever there are two visits. keep (0 to 1): the mean anyway"""
    s, w = [a.copy() for a in visits[0]]
    for s2, w2 in visits[1:]:
        both = (w > 0) & (w2 > 0)
        d = np.where(both, s / np.where(both, w, 1) - s2 / np.where(both, w2, 1), 0)
        n = ndimage.gaussian_filter(both.astype(np.float32), 6)
        d = ndimage.gaussian_filter(np.clip(d, -0.05, 0.05), 6) / np.maximum(n, 1e-3)
        u = np.where(both, np.clip((np.abs(d) - t0) / (t1 - t0), 0, 1) * (1 - keep), 0).astype(np.float32)
        a, b = np.where(d > 0, 1 - u, 1), np.where(d > 0, 1, 1 - u)
        s, w = s * a + s2 * b, w * a + w2 * b
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(w > 0, s / w, np.nan).astype(np.float32)


def clean_mosaic(visits):
    """The lowest visit where they differ, the mean on the largest object and around it (one visit can be too dark next to it),
    minus a smooth surface through the sky."""
    a = lowest(visits)
    g, obj = sky_surface(a)
    if g is None:
        print('too little empty sky: not flattened')
        return a
    lab, n = ndimage.label(obj)
    if n and len(visits) > 1:
        big = ndimage.binary_dilation(lab == np.argmax(np.bincount(lab.ravel())[1:]) + 1, iterations=3)
        keep = np.kron(big, np.ones((32, 32), np.float32))
        keep = np.pad(keep, [(0, i - j) for i, j in zip(a.shape, keep.shape)], mode='edge')
        a = lowest(visits, ndimage.gaussian_filter(keep, 40))
        g2 = sky_surface(a)[0]
        g = g if g2 is None else g2
    return a - g + np.float32(np.median(g))


# ---------- size ----------
def auto_block(nx, ny, max_mp=SCREENS):
    """Pixels to average in x and y: the least that fits in max_mp"""
    return max(1, math.ceil(math.sqrt(nx * ny / 1e6 / max_mp)))


def parse_crop(crop):
    c = {k: int(v) for k, v in re.findall(r'([xy][12])\s*=\s*(\d+)', crop)}
    if len(c) < 4:
        raise ValueError("crop: 'y1=<v>; y2=<v>; x1=<v>; x2=<v>'")
    return c


def choose_block(paths, size, max_mp=SCREENS, crop=False):
    """-> block for a size other than 'auto', and the block of 'auto' (the crop is in its pixels). For a number (the longest side)
    the picture is made at that size or larger, then resized; it is never enlarged beyond the pixels of the tiles."""
    ext = {}
    for p in paths:
        t = tile_info(p)
        ext.setdefault(t['filt'], []).append((t['x0'], t['y0'], t['x0'] + t['nx'], t['y0'] + t['ny']))
    spans = [(max(b[2] for b in e) - min(b[0] for b in e), max(b[3] for b in e) - min(b[1] for b in e)) for e in ext.values()]
    auto = max(auto_block(nx, ny, max_mp) for nx, ny in spans)
    if size == 'max':
        return 1, auto
    side = max(max(n) for n in spans)
    if crop:
        c = parse_crop(crop)
        side = min(side, max(c['y2'] - c['y1'], c['x2'] - c['x1']) * auto)
    return max(1, side // size), auto


def check_ram(nx, ny, f, tiles):
    """Raise before a mosaic that this computer has no room for (a rough estimate, on the safe side)."""
    n = nx * ny / f ** 2
    if n < 2e6 * SCREENS:
        return
    depth = sum(t['nx'] * t['ny'] for t in tiles) / (nx * ny)  # files on each other
    need = 3e9 + n * (40 + 32 * depth)
    try:
        with open('/proc/meminfo') as m:
            free = int(re.search(r'MemAvailable:\s+(\d+)', m.read())[1]) * 1024
    except (OSError, TypeError):
        return
    if need > 0.9 * free:
        raise MemoryError(f'{nx // f} x {ny // f} pixels need about {need / 1e9:.0f} GB of RAM, {free / 1e9:.0f} GB are free: '
                          'choose a smaller size (a number of pixels) or fewer tiles (exp)')


def shrink(rgb, side):
    """rgb with its longest side at most side"""
    from PIL import Image
    k = side / max(rgb.shape[:2])
    if k >= 1:
        return rgb
    ny, nx = (max(1, round(n * k)) for n in rgb.shape[:2])
    return np.asarray(Image.fromarray(rgb).resize((nx, ny), Image.LANCZOS))


def bsky_jpg(rgb, side=BSKY_SIDE, limit=BSKY_BYTES, draw=lambda a: a):
    """The largest jpg Bluesky takes, always at quality 95: fewer pixels until it fits. draw: puts the labels on.
    -> rgb as saved, bytes"""
    import io
    from PIL import Image
    full = rgb
    while True:
        rgb = draw(shrink(full, side))
        buf = io.BytesIO()
        Image.fromarray(np.ascontiguousarray(rgb[::-1])).save(buf, 'JPEG', quality=95)
        n = buf.tell()
        if n <= limit:
            return rgb, buf.getvalue()
        side = int(max(rgb.shape[:2]) * min(0.98, math.sqrt(limit / n)))  # the bytes go about as the number of pixels


# ---------- labels ----------
def find_objects(labels, wcs, shape):
    """The objects to name in a picture (wcs, shape: ny, nx) -> [(text, x, y, size in pixels or 0)], x, y from 0, y up.
    labels: see roman_plot. Tells which of the names asked for are unknown or outside."""
    import catalogs
    ny, nx = shape
    ra, dec = (float(v) for v in wcs.wcs_pix2world((nx - 1) / 2, (ny - 1) / 2, 0))
    scale = abs(wcs.wcs.cdelt[1])  # degrees per pixel
    rad = math.hypot(nx, ny) / 2 * scale

    def norm(t):
        return re.sub(r'^messier(?=\d)', 'm', re.sub(r'[^a-z0-9]', '', t.lower()))

    def place(o, text):
        x, y = (float(v) for v in wcs.wcs_world2pix(o['ra'], o['dec'], 0))
        size = pd_float(o['size']) / 60 / scale
        return (text, x, y, size) if -0.5 <= x < nx - 0.5 and -0.5 <= y < ny - 0.5 else None

    def pd_float(v):
        try:
            return float(v) if math.isfinite(float(v)) else 0.0
        except (TypeError, ValueError):
            return 0.0

    if labels is True or labels == 'leda':
        df = catalogs.nearby(ra, dec, rad) if labels == 'leda' else catalogs.openngc(ra, dec, rad)
        found = [place(o, o['label']) for _, o in df.iterrows() if o['otype'] not in ('*', '**', '?')]  # some NGC numbers are stars
        return [o for o in found if o]
    asked = labels if isinstance(labels, dict) else {n: n for n in ([labels] if isinstance(labels, str) else labels)}
    tables, out = [], []
    for name, text in asked.items():
        hit = None
        for k, get in enumerate((lambda: catalogs.openngc(ra, dec, rad), lambda: catalogs.nearby(ra, dec, rad))):  # LEDA only if needed
            if len(tables) <= k:
                tables.append(get())
            for _, o in tables[k].iterrows():
                if norm(name) in {norm(i) for i in [*o['ids'], catalogs.nickname(o['ids'])] if i}:
                    hit = place(o, text)
                    break
            if hit:
                break
        if hit:
            out.append(hit)
        else:
            print(f'label {name}: not in the picture, or not in the lists (NGC, IC, Messier, LEDA)')
    return out


def draw_labels(rgb, objs, shape):
    """Names in white with a dark outline beside the objects. rgb: first row at the bottom; objs from find_objects, in the
    pixels of a picture of this shape (rgb may be that picture resized)."""
    from matplotlib import font_manager
    from PIL import Image, ImageDraw, ImageFont
    ny, nx = rgb.shape[:2]
    k, side = nx / shape[1], max(nx, ny)
    font = ImageFont.truetype(font_manager.findfont('DejaVu Sans'), max(11, round(side * 0.018)))
    edge = max(1, round(font.size / 10))
    im = Image.fromarray(np.ascontiguousarray(rgb[::-1]))
    d, boxes = ImageDraw.Draw(im), []
    for text, x, y, size in sorted(objs, key=lambda o: -o[3]):  # the largest first, they keep their place
        x, y = (x + 0.5) * k, ny - (y + 0.5) * k
        off = max(font.size * 0.5, min(size * k / 2, side * 0.08))  # out of the bright core, but not at the edge of a large galaxy
        l, t, r, b = d.textbbox((0, 0), text, font=font, stroke_width=edge)
        w, h = r - l, b - t
        x0 = x + off if x + off + w <= nx - 2 else x - off - w
        x0 = min(max(x0, 2), max(2, nx - w - 2))
        for step in (0, 1, -1, 2, -2, 3, -3):  # not on another name
            y0 = min(max(y - h / 2 + step * h * 1.2, 2), max(2, ny - h - 2))
            if not any(x0 < q[2] and q[0] < x0 + w and y0 < q[3] and q[1] < y0 + h for q in boxes):
                break
        boxes.append((x0, y0, x0 + w, y0 + h))
        d.text((x0 - l, y0 - t), text, font=font, fill=(255, 255, 255), stroke_width=edge, stroke_fill=(0, 0, 0))
    return np.asarray(im)[::-1].copy()


# ---------- mosaic ----------
def grid(tiles, max_mp=SCREENS, block=None):
    """-> block f, the mosaic's first pixel X, Y and its size NX, NY, in blocks on the region's grid"""
    x0, y0 = min(t['x0'] for t in tiles), min(t['y0'] for t in tiles)
    nx = max(t['x0'] + t['nx'] for t in tiles) - x0
    ny = max(t['y0'] + t['ny'] for t in tiles) - y0
    f = int(block or auto_block(nx, ny, max_mp))
    check_ram(nx, ny, f, tiles)
    X, Y = x0 // f, y0 // f
    NX, NY = (x0 + nx - 1) // f - X + 1, (y0 + ny - 1) // f - Y + 1
    print(f'{len(tiles)} files, {nx} x {ny} pixels averaged by {f} -> {NX} x {NY} ({NX * NY / 1e6:.1f} MP)')
    return f, X, Y, NX, NY


def mosaic_header(t, f, X, Y):
    w = WCS(naxis=2)
    w.wcs.ctype = ['RA---TAN', 'DEC--TAN']
    w.wcs.crval = t['ref']
    # block i covers the pixels (X + i) f ... (X + i) f + f - 1 of the region's grid; its reference point is at -0.5
    w.wcs.crpix = [(-0.5 - (f - 1) / 2) / f - X + 1, (-0.5 - (f - 1) / 2) / f - Y + 1]
    w.wcs.cdelt = [-t['scale'] * f, t['scale'] * f]
    hdr = w.to_header()
    hdr['FILTER'] = t['filt'].upper()
    return hdr.tostring()


class GradientError(ValueError):
    """These files do not allow match='gradient'"""


BIG = 6  # arcmin: larger objects are masked by their size in openngc.csv when looking for empty sky


def make_gradient(paths, max_mp=SCREENS, block=None, workers=2):
    """One filter's mosaic with a brightness pattern taken off each detector, in the detector's own frame, found from the jumps
    along the seams (roman_seams/, ROMAN_MOSAIC_NOTES.md) -> dict: data, sub (what was subtracted), weight, header, filt, block.
    Raises GradientError when the files do not allow it."""
    import catalogs
    from roman_seams import gradients as gr, prep
    tiles = [tile_info(p) for p in paths]
    images = {i for t in tiles for i in t['images'] or ()}
    if not all(t['images'] for t in tiles):
        raise GradientError('the files do not list their detector images')
    f, X, Y, NX, NY = grid(tiles, max_mp, block)

    def one(t):
        r = read_tile(t, f, True)
        return r, prep.small(t)  # the file is still in the computer's memory
    parts, small = [], []
    with ThreadPoolExecutor(workers) as ex:
        for i, (t, (r, s)) in enumerate(zip(tiles, ex.map(one, tiles)), 1):
            parts.append(r)
            small.append(s)
            print(f"  {i}/{len(tiles)} {t['cell']} visit {t['visit']}", flush=True)
    try:
        m = gr.Maps(prep.maps(tiles, small, lambda *a: None))
    except AssertionError:
        raise GradientError('the files do not tell where their detectors are')
    J = gr.measure(m)
    if len(J) < 5 * m.n:
        raise GradientError(f'only {len(J)} places to compare {m.n} detector images')
    B, (ny, nx) = prep.B, m.M.shape[1:]
    ra, dec = (float(v) for v in m.w.wcs_pix2world((m.x0 + nx / 2) * B, (m.y0 + ny / 2) * B, 0))
    for _, o in catalogs.openngc(ra, dec, 2).iterrows():
        size = float(o['size'] or 0) / 60 / m.scale / B
        if float(o['size'] or 0) > BIG:
            x, y = (float(v) / B - s for v, s in zip(m.w.wcs_world2pix(o['ra'], o['dec'], 0), (m.x0, m.y0)))
            m.big.append((x, y, 0.6 * size))
    kind = '3r0.05,0.2' if len(m.M) > 1 else '2r0.1'  # one visit tells less about each detector
    fit = gr.Fit(m, J, kind=kind)
    sky = gr.empty_sky(m, np.array([fit.map(k) for k in m.K]), 32)[0]
    flat = len(sky) >= 40
    fit = gr.Fit(m, J, kind=kind, sky=sky if flat else None, flat=0.003)
    print(f"{m.n} detector images, {len(J)} places along their edges: typical step {np.median(np.abs(J['j'])):.4f} -> "
          f"{np.median(np.abs(J['j'] - fit.eqs(J) @ fit.p)):.4f}" + ('' if flat else '; little empty sky: the overall slope stays as in the files'))
    num = {k: i for i, k in enumerate(m.images)}
    step = max(1, round(24 / f))  # the pattern is smooth: calculated every 24 pixels, interpolated between
    raw, sub, weight = (np.zeros((NY, NX), np.float32) for _ in range(3))
    for t, (s, w, (bits, shares, _)) in zip(tiles, parts):
        x, y, lev = t['x0'] // f, t['y0'] // f, dict(zip(t['images'], t['levels']))
        at = np.s_[y - Y:y - Y + s.shape[0], x - X:x - X + s.shape[1]]
        raw[at] += s
        weight[at] += w
        for k, i, j, b in shares:
            yy, xx = np.mgrid[:b.shape[0] // step + 2, :b.shape[1] // step + 2] * float(step)
            yy, xx, g = (yy + y + i) * f + (f - 1) / 2, (xx + x + j) * f + (f - 1) / 2, 0
            for n in bits[k]:
                q = np.stack([xx, yy, np.ones_like(xx)], -1) @ m.aff[num[n]]
                g = g + fit.image(num[n], q) + m.level[num[n]] - lev[n]
            g = ndimage.map_coordinates(g, np.meshgrid(*[np.arange(n) / step for n in b.shape], indexing='ij'), order=1)
            sub[at][i:i + b.shape[0], j:j + b.shape[1]] += (g / len(bits[k]) * b).astype(np.float32)
    for a in (raw, sub):
        a[weight > 0] /= weight[weight > 0]
        a[weight <= 0] = np.nan
    if not flat:  # as in make_mosaic
        n = max(1, max(NX, NY) // 400)
        yy, xx = np.mgrid[:NY:n, :NX:n]
        d = sub[::n, ::n]
        ok = np.isfinite(d)
        c, gx, gy = np.linalg.lstsq(np.c_[np.ones(ok.sum()), xx[ok], yy[ok]], d[ok], rcond=None)[0]
        sub -= (c + gx * np.arange(NX)[None] + gy * np.arange(NY)[:, None]).astype(np.float32)
    sub -= np.float32(np.nanmedian(raw) - np.nanmedian(raw - sub))  # the level of the sky stays
    return {'data': raw - sub, 'sub': sub, 'weight': weight, 'header': mosaic_header(tiles[0], f, X, Y), 'filt': tiles[0]['filt'], 'block': f}


def show_gradient(m, path):
    """Picture of a make_gradient mosaic: before, what was subtracted, after, with the faint light brightened"""
    from matplotlib.figure import Figure
    n = max(1, max(m['data'].shape) // 1200)
    a, s = m['data'][::n, ::n], m['sub'][::n, ::n]
    lo, hi = np.nanpercentile(a, 3) - 0.01, np.nanpercentile(a, 3) + 0.035
    lim = max(float(np.nanpercentile(np.abs(s), 98)), 1e-4)
    fig = Figure(figsize=(24, 8.6 * a.shape[0] / a.shape[1] + 0.6), layout='tight')
    for ax, d, name, kw in zip(fig.subplots(1, 3), (a + s, s, a), ('before (as in the files)', 'subtracted', 'after'),
                               ({'cmap': 'gray', 'vmin': lo, 'vmax': hi}, {'cmap': 'RdBu_r', 'vmin': -lim, 'vmax': lim}, {'cmap': 'gray', 'vmin': lo, 'vmax': hi})):
        im = ax.imshow(d, origin='lower', **kw)
        ax.set_title(f"{m['filt'].upper()} {name}", fontsize=16)
        ax.axis('off')
        fig.colorbar(im, ax=ax, orientation='horizontal', fraction=0.04, pad=0.02)
    fig.savefig(path, dpi=100)
    print(f'saved {path}')


def make_mosaic(paths, max_mp=SCREENS, block=None, workers=2):
    """One filter's tiles of one projection region -> dict: data (background matched by detector),
    files (matched by file), raw (not matched), min (not matched, the lowest file at each pixel instead of the mean),
    clean (see clean_mosaic), weight (float32,
    north up in FITS order, east left), header (WCS text), offsets. block: pixels averaged in x and y; None: the
    least that fits in max_mp. Mosaics with the same block have pixels at the same places, whatever the tiles or filter."""
    tiles = [tile_info(p) for p in paths]
    f, X, Y, NX, NY = grid(tiles, max_mp, block)
    detectors = all(t['images'] for t in tiles)
    if not detectors:
        print('the files do not list their detector images: background matched by file only')
    parts, dets = [], []
    with ThreadPoolExecutor(workers) as ex:
        for i, (t, (s, w, d)) in enumerate(zip(tiles, ex.map(lambda t: read_tile(t, f, detectors), tiles)), 1):
            dets.append(d)
            parts.append((s, w, t['x0'] // f - X, t['y0'] // f - Y))
            print(f"  {i}/{len(tiles)} {t['cell']} visit {t['visit']}", flush=True)
    off = offsets(tiles, parts)
    planes = Planes(tiles, dets) if detectors else None
    if planes:
        print(f'{planes.n} detector images matched: typical step {planes.before:.4f} -> {planes.after:.4f}')
    raw, files, weight = (np.zeros((NY, NX), np.float32) for _ in range(3))
    low = np.full((NY, NX), np.inf, np.float32)
    visits = {}
    for t, (s, w, x, y), o, d in zip(tiles, parts, off, dets):
        at = np.s_[y:y + s.shape[0], x:x + s.shape[1]]
        low[at] = np.minimum(low[at], np.where(w > 0, s / np.where(w > 0, w, 1), np.inf))  # no empty (0, NaN) pixels in s, w
        raw[at] += s
        files[at] += s - np.float32(o) * w
        one = visits.setdefault(t['visit'], np.zeros((2, NY, NX), np.float32))
        one[0][at] += s if planes else s - np.float32(o) * w
        one[1][at] += w
        if planes:
            lev = dict(zip(t['images'], t['levels']))
            for k, i, j, b in d[1]:
                yy, xx = np.ogrid[y + i:y + i + b.shape[0], x + j:x + j + b.shape[1]]
                c = planes.at(d[0][k], (X + xx) * f + (f - 1) / 2, (Y + yy) * f + (f - 1) / 2) - np.mean([lev[n] for n in d[0][k]])
                one[0, y + i:y + i + b.shape[0], x + j:x + j + b.shape[1]] -= (c * b).astype(np.float32)
        weight[at] += w
    visits = list(visits.values())
    data = sum(v[0] for v in visits) if planes else files.copy()
    clean = clean_mosaic(visits)
    del visits
    for a in (raw, files, data):
        a[weight > 0] /= weight[weight > 0]
        a[weight <= 0] = np.nan
    low[~np.isfinite(low)] = np.nan
    if planes:  # a slope over the whole mosaic makes no steps, so the fit cannot know it: keep the slope of the files
        n = max(1, max(NX, NY) // 400)
        yy, xx = np.mgrid[:NY:n, :NX:n]
        d = (data - raw)[::n, ::n]
        ok = np.isfinite(d)
        c, gx, gy = np.linalg.lstsq(np.c_[np.ones(ok.sum()), xx[ok], yy[ok]], d[ok], rcond=None)[0]
        data -= (c + gx * np.arange(NX)[None] + gy * np.arange(NY)[:, None]).astype(np.float32)
    data += np.float32(np.nanmedian(raw) - np.nanmedian(data))  # and the level of the sky
    clean += np.float32(np.nanmedian(raw) - np.nanmedian(clean))
    return {'data': data, 'files': files, 'raw': raw, 'min': low, 'clean': clean, 'weight': weight,
            'header': mosaic_header(tiles[0], f, X, Y), 'filt': tiles[0]['filt'], 'block': f,
            'offsets': {os.path.basename(p): float(o) for p, o in zip(paths, off)}}


def load(folder, filt=None, exp='*_coadd.asdf', region=None, max_mp=SCREENS, block=None, pkl=True, workers=2, gradient=False):
    """The mosaic of a folder's tiles: from its pkl if that was made of the same files at the same size, else made (and
    saved as roman_<filter>.pkl, or roman_<filter>_x50y71.pkl for exp='*x50y71*'; with _block1 at its end for block=1). gradient: that of make_gradient,
    in its own pkl (_detgrad at its end), with a picture of what was subtracted. See roman_plot for the arguments."""
    paths = [p for p in sorted(glob(os.path.join(folder, exp))) if parse_name(p)]
    have = sorted({parse_name(p)['filt'] for p in paths})
    if filt is None and len(have) > 1:
        raise ValueError(f'the folder has {", ".join(have)}: choose one with filt')
    filt = (filt or (have[0] if have else '')).lower()
    paths = [p for p in paths if parse_name(p)['filt'] == filt]
    name = pkl if isinstance(pkl, str) else f'roman_{filt or "f???"}{exp_tag(exp)}{f"_block{block}" if block else ""}.pkl'
    if gradient:
        name = re.sub(r'(\.pkl)?$', '_detgrad.pkl', name, count=1)
    name = os.path.join(folder, name)
    if not paths:  # the tiles are gone: the pkl is enough
        old = (sorted(glob(name)) or sorted(glob(re.sub(r'_block\d+(?=(_detgrad)?\.pkl$)', '', name)))) if pkl else []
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
    m = (make_gradient if gradient else make_mosaic)(good, max_mp, block, workers)
    if gradient and pkl:
        show_gradient(m, re.sub(r'roman_(?=[^/]*$)|_detgrad\.pkl$', lambda q: 'subtracted_' if q[0] == 'roman_' else '.jpg', name))
    m['key'] = key
    if pkl:
        with open(name + '.part', 'wb') as f:
            pickle.dump(m, f, protocol=4)
        os.replace(name + '.part', name)
        print(f'saved {name}')
    return m


def same_grid(ms):
    """Mosaics of one block size and sky projection, cut to the pixels of the smallest rectangle with data in all of them."""
    f = ms[0]['block']
    at = []
    for m in ms:
        h = fits.Header.fromstring(m['header'])
        at.append([round((-0.5 - (f - 1) / 2) / f + 1 - h[k]) for k in ('CRPIX2', 'CRPIX1')])  # Y, X of make_mosaic
    lo = np.max(at, 0)
    hi = np.min([np.add(a, m['data'].shape) for a, m in zip(at, ms)], 0)
    if (hi <= lo).any():
        raise ValueError('the filters do not overlap')
    return [np.s_[lo[0] - y:hi[0] - y, lo[1] - x:hi[1] - x] for y, x in at]


def roman_plot(folder, filt=None, method=None, func=None, adj_args={'factor': 2}, cmap='orange', png=None, plot=False, pkl=True,
               match=True, crop=False, max_mp=SCREENS, block=None, exp='*_coadd.asdf', region=None, workers=2, blue=0.5,
               fill=False, size='auto', labels=False):
    """
    Mosaic of the level-3 tiles in a folder, stretched as in Color Lab: the filters combined in color, as auto_plot does
    for JWST, or one filter.
    Parameters
    ----------
    folder: str
        path, or name inside /media/yuval/PNY/Roman/
    filt: None | str | list
        None: all the filters in the folder. 'f062': only this one. ['f062', 'f158', 'f213']: these, in any order
    method: None | str
        how to combine the filters:
        'filt05' (None does this too, with more than one filter): a color for each filter by its wavelength
        'rrgggbb': three groups by wavelength, the longest red; with three filters one each
    func: None | 'log1' | 'asinh' | callable
        applied to the data of each filter before level_adjust
    adj_args: dict
        for Color Lab's level_adjust: factor (1 to 4, or None: linear), lims (lowest and highest quantile, [0.03, 0.98])
    cmap: str
        for one filter: 'orange' (as the preview images), 'gray', or any matplotlib colormap
    png: None | str | False
        file name, jpg or png; None: a name made of the filter or method, func, factor and cmap; False: not saved
    plot: bool
        show it
    pkl: bool | str
        True (default): keep each filter's mosaic, before func and level_adjust, in roman_<filter>.pkl in the folder and use it
        next time. It is made again when the tiles or the size changed. str: another file name (one filter only)
    match: bool | 'gradient' | 'file' | 'min' | 'clean'
        True (default): the background matched between detector images (a plane for each, see Planes); 'file': one level for
        each file; False: as in the files; 'min': as in the files, and where files overlap the lowest value (not 0 or NaN) instead
        of the mean; 'clean': matched as True, the lowest visit where they differ, and the sky flattened (takes away real
        light that is wider than the objects: not for a nebula that fills the picture). All five are in the pkl.
        'gradient': a brightness pattern taken off each detector, found from the jumps along the detector edges (as for our
        Antennae). In its own pkl; what was subtracted is in subtracted_<filter>.jpg, look at it. Where it cannot be done: as True.
    crop: False | str
        'y1=<v>; y2=<v>; x1=<v>; x2=<v>' in mosaic pixels as shown by plot=True (y up); the stretch is of the cropped part.
        With another size it is still in the pixels of size='auto', so the same crop works for every size.
    size: 'auto' | 'max' | int | 'bsky'
        'auto' (default): as max_mp and block say
        'max': every pixel of the tiles (5000 x 5000 for one). Stops before it starts when the RAM is not enough
        int: the longest side in pixels, e.g. 4000 (not enlarged when the tiles, or the crop, have less)
        'bsky': the largest jpg Bluesky takes: up to 4000 pixels and 2 MB, at quality 95: fewer pixels until it fits
        The size is in the name of the picture, and each block has its own pkl.
    labels: bool | 'leda' | list | dict
        True: the names of the NGC, IC and Messier objects in the picture (from docs/openngc.csv, no server needed)
        'leda': also the other galaxies of LEDA, by their UGC, ESO or LEDA number (from VizieR; can be many)
        ['M 51', 'NGC 5195']: only these; {'M 51': 'Whirlpool Galaxy'}: with your own words
        '_labels' is added to the name of the picture.
    max_mp: float
        size of the mosaic in megapixels at most (8.3: 3840 x 2160); block: or how many pixels to average, e.g. 4
    exp: str
        which files, as in auto_plot: '*x50y71*' is one tile in all its filters (the IDs are on the tiles of the news page's
        grid), '*x50y7[01]*' two, '*y71*' a row. The pkl and the picture get the choice in their names.
    region: str
        which sky projection (the 180m18 of 180m18x44y37) if there is more than one
    workers: int
        tiles read at the same time, about 0.5 GB of RAM each
    blue: float
        for filt05: 0.5 (default), 0: the shortest filter less blue, 1: pure blue (Color Lab's Blue %)
    fill: bool
        fill small holes (centers of bright stars) from the pixels around them
    Returns
    -------
    rgb: np.ndarray (ny, nx, 3) uint8, first row at the bottom (origin='lower')
    """
    import matplotlib.pyplot as plt
    if not (isinstance(match, bool) or match in ('gradient', 'file', 'min', 'clean')):
        raise ValueError("match: True, False, 'gradient', 'file', 'min' or 'clean'")
    if method not in (None, 'filt05', 'rrgggbb'):
        raise ValueError("method: 'filt05' or 'rrgggbb'")
    if not os.path.isdir(folder):
        folder = os.path.join(DRIVE, folder)
    if not os.path.isdir(folder):
        raise FileNotFoundError(f'cannot find {folder}')
    if not (size in ('auto', 'max', 'bsky') or isinstance(size, (int, np.integer)) and not isinstance(size, bool) and size > 0):
        raise ValueError("size: 'auto', 'max', 'bsky' or the longest side in pixels")
    if size != 'auto' and block:
        raise ValueError('choose size or block, not both')
    if size == 'bsky' and png and not png.lower().endswith(('.jpg', '.jpeg')):
        raise ValueError("size='bsky' is saved as jpg")
    paths = [p for p in sorted(glob(os.path.join(folder, exp))) if parse_name(p)]
    names = [parse_name(p) for p in paths]
    if filt is None:
        filts = {n['filt'] for n in names} or {m[1] for m in (re.fullmatch(rf'roman_(f\d{{3}}){re.escape(exp_tag(exp))}\.pkl', q) for q in os.listdir(folder)) if m}
    else:
        filts = {f.lower() for f in ([filt] if isinstance(filt, str) else filt)}
    filts = sorted(filts)
    key = {'file': 'files', 'min': 'min', 'clean': 'clean', False: 'raw'}.get(match, 'data')
    tag, zoom = f'block{block}' if block else '', 1
    if size != 'auto':
        tag, side = str(size), BSKY_SIDE if size == 'bsky' else size
        use = [(p, n) for p, n in zip(paths, names) if n['filt'] in filts]
        regions = [n['region'] for _, n in use]
        region = region or (max(sorted(set(regions)), key=regions.count) if regions else None)
        good = []
        for p, n in use:
            try:
                if n['region'] == region:
                    read_tree(p)
                    good.append(p)
            except ValueError:
                pass  # load tells
        if good:
            block, auto = choose_block(good, side, max_mp, crop)
            zoom = auto / block
            if block == auto:
                block = None  # the pkls of 'auto'
        elif size == 'max':
            raise FileNotFoundError(f"size='max' needs the tiles ({exp}) in {folder}")

    def get(f, block):  # only the image that is used: the others take five times its RAM
        if match == 'gradient':
            try:
                m = load(folder, f, exp, region, max_mp, block, pkl, workers, True)
                return {k: m[k] for k in ('data', 'header', 'block', 'filt')}
            except GradientError as e:
                print(f'{f}: no gradients by detector ({e}): matched as with match=True')
        m = load(folder, f, exp, region, max_mp, block, pkl, workers)
        return {'data': m[key], 'header': m['header'], 'block': m['block'], 'filt': m['filt']}

    if len(filts) < 2:
        if method:
            raise ValueError(f'{method} needs two filters or more, found: {", ".join(filts) or "none"}')
        ms = [get(filts[0] if filts else None, block)]
    else:
        method = method or 'filt05'
        if method == 'rrgggbb' and len(filts) < 3:
            raise ValueError('rrgggbb needs three filters or more')
        if isinstance(pkl, str):
            raise ValueError('pkl: a file name is for one filter only')
        regions = [n['region'] for n in names if n['filt'] in filts]
        region = region or (max(sorted(set(regions)), key=regions.count) if regions else None)
        ms = [get(f, block) for f in filts]
        most = max(m['block'] for m in ms)
        ms = [m if m['block'] == most else get(f, most) for f, m in zip(filts, ms)]
        if len({fits.Header.fromstring(m['header'])['CRVAL1'] for m in ms}) > 1:
            raise ValueError('the filters are on different sky projections')
    cuts = same_grid(ms)
    imgs = [m['data'][at].copy() for m, at in zip(ms, cuts)]
    left, low = cuts[0][1].start, cuts[0][0].start  # first pixel of the picture in the first mosaic
    if crop:
        c = {k: round(v * zoom) for k, v in parse_crop(crop).items()}
        imgs = [a[c['y1']:c['y2'], c['x1']:c['x2']].copy() for a in imgs]
        left, low = left + c['x1'], low + c['y1']
    if fill:
        imgs = [cl.fill_gaps(a)[0] for a in imgs]
    fname = func if isinstance(func, str) else getattr(func, '__name__', 'func') if func else ''
    if isinstance(func, str):
        func = {'log1': cl.log1, 'log': cl.log1, 'asinh': cl.asinh}[func]
    full = np.all([np.isfinite(a) for a in imgs], 0)  # a pixel without one of the filters would have a false color
    layers = []
    for a in imgs:
        a[~full] = np.nan
        if func:
            with np.errstate(invalid='ignore'):
                a = func(a)
        layers.append(np.nan_to_num(cl.level_adjust(a, **adj_args)).astype(np.float32))
    if len(filts) > 1:
        if method == 'filt05':
            cols = cl.colors_by_filt([int(f[1:]) for f in filts], blue)
        else:  # the middle group is the largest, as in auto_plot
            n, k = len(filts), max(1, len(filts) // 3)
            part = [2] * k + [1] * (n - 2 * k) + [0] * k  # short wavelengths first
            cols = [np.eye(3)[c] / part.count(c) for c in part]
        print(f'{method}:', ', '.join(f'{f} ({", ".join(f"{v:.2f}" for v in c)})' for f, c in zip(filts, cols)))
        rgb = np.zeros(layers[0].shape + (3,), np.float32)
        for a, c in zip(layers, cols):
            rgb += a[..., None] * np.asarray(c, np.float32)
        rgb = np.clip(cl.blc_image(rgb / rgb.max()), 0, 1)
    else:
        rgb = plt.get_cmap(CMAPS.get(cmap, cmap))(layers[0])[..., :3]
    rgb = (rgb * 255).round().astype(np.uint8)
    shape, objs = rgb.shape[:2], []
    if labels:
        w = WCS(fits.Header.fromstring(ms[0]['header']))
        w.wcs.crpix = w.wcs.crpix - [left, low]
        objs = [o for o in find_objects(labels, w, shape) if full[max(0, round(o[2]) - 20):round(o[2]) + 21, max(0, round(o[1]) - 20):round(o[1]) + 21].any()]
        print('labels:', ', '.join(o[0] for o in objs) or 'none')
    if size == 'bsky':
        rgb, jpg = bsky_jpg(rgb, draw=lambda a: draw_labels(a, objs, shape) if objs else a)
    else:
        if size not in ('auto', 'max'):
            rgb = shrink(rgb, size)
        if objs:
            rgb = draw_labels(rgb, objs, shape)
    if png is None:
        color = [method, '-'.join(filts) if filt else '', f'blue{blue * 100:g}' if method == 'filt05' and blue != 0.5 else '']
        bits = [*(color if len(filts) > 1 else [f"roman_{ms[0]['filt']}"]), fname, f"fac{adj_args.get('factor', 4)}", '' if len(filts) > 1 else cmap,
                {'gradient': 'gradient', 'file': 'filematch', 'min': 'min', 'clean': 'clean', False: 'nomatch'}.get(match, ''), 'fill' if fill else '', 'crop' if crop else '', exp_tag(exp)[1:], tag, 'labels' if labels else '']
        png = '_'.join(b for b in bits if b) + '.jpg'
    if png:
        path = png if os.path.dirname(png) else os.path.join(folder, png)
        if size == 'bsky':
            with open(path, 'wb') as f:
                f.write(jpg)
        else:
            kw = {'pil_kwargs': {'quality': 95}} if path.lower().endswith(('jpg', 'jpeg')) else {}
            plt.imsave(path, rgb, origin='lower', **kw)
        print(f'saved {path} ({rgb.shape[1]} x {rgb.shape[0]}, {os.path.getsize(path) / 1e6:.1f} MB)')
    if plot:
        plt.figure()
        plt.imshow(rgb, origin='lower')
        plt.show()
    return rgb
