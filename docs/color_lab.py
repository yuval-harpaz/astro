"""Python core of color_lab.html (https://yuval-harpaz.github.io/astro/color_lab.html).

Runs inside Pyodide (web worker), and is also embedded as-is in the stand-alone script the page generates
for running locally (see run_local at the bottom).

Pipeline, following the color bot (astro_jwst_news_color.py) defaults:
  read SCI only (HTTP range requests to the STScI S3 mirror) -> block-average to ~max_mp megapixels
  -> fill holes (vectorized version of astro_fill_holes.hole_func_fill, func='max', 5x5)
  -> reproject to the first chosen layer (WCS + scipy map_coordinates, bilinear)
  -> level_adjust(factor=2) per layer -> mean per channel (green = (R+B)/2 if no green)
  -> NaN to 0 -> grey_zeros(replace=np.max) -> uint8
Reprojected layers are cached per reference, so stretch settings can be changed without reprojecting.
"""
import gc
import io
import os
import re
import time
import urllib.parse
import urllib.request
import warnings
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS, FITSFixedWarning
from astropy.wcs.utils import proj_plane_pixel_scales
from scipy import ndimage
from scipy.ndimage import map_coordinates, maximum_filter, label
from numpy.lib.stride_tricks import sliding_window_view as _swv

warnings.simplefilter('ignore', FITSFixedWarning)

VERSION = '1.3'  # bump, commit, then tag colorlab-v<VERSION> (minor: fixes, features, changes for particular cases; major: most images look different)

S3 = 'https://stpubdata.s3.amazonaws.com/jwst/public/'
S3_HST = 'https://stpubdata.s3.amazonaws.com/hst/public/'
RAW = {}     # name -> (data float32 2D, WCS, block factor, (full nx, full ny)), downsampled and hole-filled
REPROJ = {}  # (name, ref, align, (dx, dy)) -> float32 2D on ref grid, with a nudge of (dx, dy) ref pixels built in
MOVING = {}  # name -> True for moving targets (HST MTFLAG = T, JWST TARGTYPE = MOVING): align by pixels, not by sky
BAKED = {}   # (name, ref, align, ref shape) -> nudge (dx, dy) in ref pixels built into the reprojection ("Fill edges")
GRID = {}    # ref -> (shape, WCS, signature, names): reference grid extended to cover mosaic tiles (set_grid)
CRMASK = {}  # name -> fraction of cosmic-ray pixels removed in each pixel of the layer (same grid as RAW data)
WCSNAME = {}  # name -> WCSNAME of the SCI header: HST '...GAIA...' = aligned to Gaia, others can be off by ~1 arcsec
_T0 = [time.time()]


def reset_clock():
    _T0[0] = time.time()


def step(msg):
    print(f'[{time.time() - _T0[0]:6.1f}s] {msg}', flush=True)


# {file name: [filter label, wavelength in nm]}, given by the page (or the local script) for files whose name has no
# filter, e.g. HST jfq8jq010_drc.fits. JWST names carry the filter, F444W -> 444 x 10 nm.
FILTERS = {}


def set_filters(filters):
    if hasattr(filters, 'to_py'):
        filters = filters.to_py()
    FILTERS.update({k: [str(v[0]), float(v[1])] for k, v in (filters or {}).items()})


def filt_num(name):
    """Filter number like astro_utils.filt_num: the last [-_]fNNN in the name (f444w -> 444, f2550w -> 2550)."""
    m = re.findall(r'[-_]f(\d{3,4})', name.lower())
    return int(m[-1]) if m else 0


def wavelength(name):
    """Pivot-ish wavelength in nm for sorting and filt05 colors (JWST filter numbers are in units of 10 nm)."""
    if name in FILTERS:
        return FILTERS[name][1]
    return filt_num(name) * 10.0


def short(name):
    """jw07321-o004_t002_nircam_clear-f444w_i2d.fits -> f444w"""
    if name in FILTERS:
        return FILTERS[name][0]
    m = re.findall(r'[-_](f\d{3,4}[a-z]*\d?)', name.lower())
    return m[-1] if m else name


# ---------- stretch, copied from bot_grabber.py ----------
def to1(x):
    return 0.5 + (2.0 * x - 2.0) / (2 * np.sqrt((2.0 * x - 2.0) * (2.0 * x - 2.0) + 1.0))


def expand_highs(x):
    return np.piecewise(x, [x <= 0.9, x > 0.9],
                        [lambda x: x * 0.8 / 0.9, lambda x: 100.0 / 9.0 * (x - 0.9) ** 2 + 0.8 * x / 0.9])


def image_histogram_equalization(image, number_bins=10000, ignore0=False, sample=None):
    # color_lab addition: sample (bool mask) = build the histogram from these pixels only, apply it to all
    shape = image.shape
    image = image.flatten()
    if ignore0:
        include = image > 0
    else:
        include = np.ones(len(image), bool)
    hist_from = include if sample is None else include & sample.flatten()
    image_histogram, bins = np.histogram(image[hist_from], number_bins, density=True)
    cdf = image_histogram.cumsum()
    cdf = cdf / cdf[-1]
    image[include] = np.interp(image[include], bins[:-1], cdf)
    return image.reshape(shape)


def nanmask(arr):
    mask = np.isnan(arr)
    if np.sum(mask) > 0:
        arr[mask] = 0
    else:
        mask = None
    return arr, mask


def level_adjust(fits_arr, negative='consider', lims=[0.03, 0.98], factor=4.0, ignore0=False, sample=None):
    # color_lab addition: sample (bool mask, e.g. a galaxy nucleus) = take the limits and the histogram
    # equalization from these pixels only, and apply them to the whole image
    fits_arr, mask = nanmask(fits_arr)
    hist_dat = fits_arr.flatten() if sample is None else fits_arr[sample]
    if negative == 'consider':
        hist_dat = hist_dat[np.nonzero(hist_dat)]
    else:
        hist_dat = hist_dat[hist_dat > 0]
    nonzeros = np.abs(np.sign(fits_arr))
    if lims[1] > 1:
        minval, maxval = lims
    else:
        minval = np.quantile(hist_dat, lims[0])
        maxval = np.quantile(hist_dat, lims[1])
    # color_lab change: pixels below the lower limit are left out of the histogram equalization and stay dark
    # (the original's ignore0 behavior), so the lower limit works for every factor. The original also hard-clipped
    # non-default limits to [0, 1] before to1(), capping highlights at expand_highs(0.75) = 0.667 (170/255);
    # here the highs are clipped only at the 99.8% quantile, as in the original's default path.
    rescaled = (fits_arr - minval) / (maxval - minval)
    if sample is None:
        rescaled_no_outliers = np.maximum(rescaled, 0.0)
        rescaled_no_outliers = np.minimum(rescaled_no_outliers, np.quantile(rescaled_no_outliers, 1.0 - 0.002))
    else:  # outside the sampled range saturates (to1 below still uses the unclipped values)
        rescaled_no_outliers = np.clip(rescaled, 0.0, 1.0)
    ignore0 = True
    if factor is None:
        adjusted = rescaled
    else:
        img_eqd = image_histogram_equalization(rescaled_no_outliers, ignore0=ignore0, sample=sample)
        img_eqd = (pow(img_eqd, factor) + pow(img_eqd, factor * 2) + pow(img_eqd, factor * 4)) / 3.0
        adjusted = expand_highs((img_eqd + to1(rescaled)) * 0.5)
    if mask is not None:
        adjusted[mask] = np.nan
    return np.clip(adjusted * nonzeros, 0.0, 1.0)


def grey_zeros(img, bad=[0, 1, 2], thr=0, replace=np.min):
    # copied from astro_utils.py
    for bd in bad:
        okay = [0, 1, 2]
        okay.pop(bd)
        layer = img[..., bd]
        mask = layer <= thr
        layer[mask] = replace(img[..., okay], 2)[mask]
        img[..., bd] = layer
    return img


def log1(arr):
    # copied from astro_utils.py, shown as "log" in the GUI
    arr[arr < 0] = 0
    arr += 1
    arr = np.log10(arr)
    return arr


def asinh(arr):
    # copied from astro_utils.py
    arr = np.arcsinh(arr)
    return arr


def blc_image(img):
    # copied from astro_utils.py (float version): per channel, subtract the non-zero minimum and divide by max
    for ii in range(3):
        layer = img[..., ii]
        layer[layer <= 0] = np.nan
        layer = layer - np.nanmin(layer)
        layer = layer / np.nanmax(layer)
        layer[np.isnan(layer)] = 0
        img[..., ii] = layer
    return img


# matplotlib's 'hsv' colormap segment data (x, value), so colors match auto_plot without importing matplotlib
_HSV = {'red': [(0.0, 1.0), (0.15873, 1.0), (0.174603, 0.96875), (0.333333, 0.03125), (0.349206, 0.0), (0.666667, 0.0),
                (0.68254, 0.03125), (0.84127, 0.96875), (0.857143, 1.0), (1.0, 1.0)],
        'green': [(0.0, 0.0), (0.15873, 0.9375), (0.174603, 1.0), (0.507937, 1.0), (0.666667, 0.0625), (0.68254, 0.0), (1.0, 0.0)],
        'blue': [(0.0, 0.0), (0.333333, 0.0), (0.349206, 0.0625), (0.507937, 1.0), (0.84127, 1.0), (0.857143, 0.9375), (1.0, 0.09375)]}


def hsv_cmap(x):
    """Same as matplotlib.cm.hsv(x)[:, :3] (256-entry lookup table)."""
    lut_x = np.linspace(0, 1, 256)
    lut = np.stack([np.interp(lut_x, *zip(*_HSV[c])) for c in ['red', 'green', 'blue']], 1)
    return lut[np.clip((np.asarray(x) * 256).astype(int), 0, 255)]


def colors_by_filt(filt, subtract_blue=0.5):
    """Colors of astro_utils.assign_colors_by_filt (method='filt05', colormap='hsv'): long wavelength red,
    short wavelength blue/violet."""
    filt = np.asarray(filt, float)
    filtnorm = filt - filt.min() * subtract_blue
    filtnorm = filtnorm / filtnorm.max()
    return [tuple(c) for c in hsv_cmap((1 - filtnorm) * 0.680)]


def shift_layer(img, dx, dy):
    """Move the image content dx pixels right and dy pixels up (array rows increase upward in FITS)."""
    if not dx and not dy:
        return img
    out = np.full_like(img, np.nan)
    ny, nx = img.shape
    if abs(dx) >= nx or abs(dy) >= ny:
        return out
    out[max(dy, 0):ny + min(dy, 0), max(dx, 0):nx + min(dx, 0)] = img[max(-dy, 0):ny + min(-dy, 0), max(-dx, 0):nx + min(-dx, 0)]
    return out


# ---------- hole filling, vectorized astro_fill_holes.hole_func_fill(func='max') ----------
def largest_cluster_mask(labels, min_size=0.01):
    if labels.max() == 0:
        return np.zeros(labels.shape, bool)
    unique_labels, counts = np.unique(labels[labels > 0], return_counts=True)
    if np.max(counts) < (labels.shape[0] * labels.shape[1] * min_size):
        return np.zeros(labels.shape, bool)
    return labels == unique_labels[np.argmax(counts)]


def fill_holes(img, size=5, n_iter=100):
    """Holes = NaN or <= nanmin, inside the image footprint (per row and per column), excluding the largest
    NaN cluster (the outside). Each iteration sets holes to the max of their valid size x size neighbours."""
    fill_below = np.nanmin(img)
    nan_labels, _ = label(np.isnan(img))
    cluster = largest_cluster_mask(nan_labels)
    del nan_labels
    ny, nx = img.shape
    edge = size // 2 + 1
    interior = np.zeros(img.shape, bool)
    interior[edge:ny - edge, edge:nx - edge] = True
    n_holes0 = None
    for it in range(n_iter):
        img[np.isnan(img)] = fill_below
        img[img <= fill_below] = fill_below
        valid = img > fill_below
        inside = (np.cumsum(valid, 1) > 0) & (np.cumsum(valid[:, ::-1], 1)[:, ::-1] > 0)
        inside &= (np.cumsum(valid, 0) > 0) & (np.cumsum(valid[::-1], 0)[::-1] > 0)
        holes = ~valid & inside & ~cluster & interior
        n = int(holes.sum())
        if n_holes0 is None:
            n_holes0 = n
        if n == 0:
            img[~inside] = np.nan  # like hole_func_fill, which breaks before restoring the outside to fill_below
            break
        mx = maximum_filter(np.where(valid, img, -np.inf), size=size)
        fill = mx[holes]
        fill[~np.isfinite(fill)] = fill_below
        img[holes] = fill
    if cluster.any():
        img[cluster] = np.nan
    return img, n_holes0, it


GAP_THIN = 15  # native pixels: narrower NaN gaps (dead rows, bad columns) are filled even where they run into the outside;
# wider ones (the WFC3/UVIS and ACS chip gaps, ~30-50 pixels) stay missing, so grey missing paints them from the other colors


def fill_gaps(img, thin=GAP_THIN, n_iter=100):
    """HST: missing data is NaN (no_data), and 0 or the minimum can be real (photon counting), so only NaN holes
    are filled: inside the footprint (data on both sides along the row and the column) and either not part of the
    outside (largest NaN cluster) or thinner than `thin` pixels (dead rows and bad columns, which can run into the
    outside; `thin` is on the binned grid: GAP_THIN / block factor). Each iteration gives holes next to data the mean of their valid 3 x 3 neighbours, so a dead row gets
    the level of its surroundings instead of their brightest pixel. Returns img, holes, iterations."""
    nan = np.isnan(img)
    if not nan.any():
        return img, 0, 0
    labels, _ = label(nan)
    outside = largest_cluster_mask(labels)
    del labels
    valid = ~nan
    inside = (np.cumsum(valid, 1) > 0) & (np.cumsum(valid[:, ::-1], 1)[:, ::-1] > 0)
    inside &= (np.cumsum(valid, 0) > 0) & (np.cumsum(valid[::-1], 0)[::-1] > 0)
    thin_nan = nan & ~ndimage.binary_opening(nan, np.ones((thin, thin), bool))
    holes = nan & inside & (~outside | thin_nan)
    n0 = int(holes.sum())
    it = 0
    for it in range(1, n_iter + 1):
        v = np.isfinite(img)
        cnt = ndimage.uniform_filter(v.astype(np.float32), 3)
        tot = ndimage.uniform_filter(np.where(v, img, 0).astype(np.float32), 3)
        new = holes & ~v & (cnt > 0.05)
        if not new.any():
            break
        img[new] = tot[new] / cnt[new]
        holes &= ~new
        if not holes.any():
            break
    return img, n0, it


EUCLID_DARK_SIG = 5.0    # NISP: a pixel this many x the local noise below its 5x5 median,
EUCLID_DARK_RATIO = 0.9  # and below this fraction of it, was averaged with missing (0) pixels in the coarser tiles


def fill_euclid_nisp(img):
    """fill_euclid, then pixels diluted with missing ones (dark dots and thin lines, sharper than the PSF) as well."""
    img, n, k = fill_euclid(img)
    for _ in range(2):
        good = np.isfinite(img)
        if n == 0 or not good.any():
            break
        x = np.where(good, img, np.median(img[good]))
        med = ndimage.median_filter(x, 5)
        dark = good & (x < EUCLID_DARK_RATIO * med) & (_speck_snr(img, 64, 5) < -EUCLID_DARK_SIG)
        if not dark.any():
            break
        img[dark] = np.nan
        img, m, _ = fill_euclid(img)
        n += m
    return img, n, k


def fill_euclid(img):
    """Euclid: missing data is NaN (ESA's 0 = no valid exposure: saturated cores, persistence, masked ghosts, bad pixels). NaN
    regions that reach the edge of the cutout are the outside of the coverage and stay, unless thin (fill_gaps); all
    others are filled smoothly from their rim, whatever their size: a pyramid of NaN-aware 2 x 2 means, filled from
    the coarsest level down with bilinear interpolation, so wide holes cost no more than narrow ones. Returns img,
    hole pixels, levels."""
    nan = np.isnan(img)
    if not nan.any() or nan.all():
        return img, 0, 0
    labels, _ = label(nan)
    border = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
    outside = np.isin(labels, border[border > 0])
    del labels
    holes = nan & ~outside
    if not holes.any():
        return fill_gaps(img)
    levels = [(np.where(nan, 0, img).astype(np.float32), (~nan).astype(np.float32))]  # (mean, valid)
    while min(levels[-1][0].shape) > 2 and (levels[-1][1] == 0).any():
        v, w = levels[-1]
        py_, px_ = v.shape[0] % 2, v.shape[1] % 2
        v, w = np.pad(v, ((0, py_), (0, px_))), np.pad(w, ((0, py_), (0, px_)))
        blk = lambda a: a[::2, ::2] + a[1::2, ::2] + a[::2, 1::2] + a[1::2, 1::2]
        tot, cnt = blk(v * w), blk(w)
        levels.append((np.where(cnt > 0, tot / np.maximum(cnt, 1), 0).astype(np.float32), (cnt > 0).astype(np.float32)))
    v, w = levels[-1]
    full = np.where(w > 0, v, (v * w).sum() / max(w.sum(), 1))
    for v, w in levels[-2::-1]:
        ny, nx = v.shape
        yy, xx = (np.arange(ny) - 0.5) / 2, (np.arange(nx) - 0.5) / 2  # bilinear, sample centers
        y0 = np.clip(np.floor(yy).astype(int), 0, max(full.shape[0] - 2, 0))
        x0 = np.clip(np.floor(xx).astype(int), 0, max(full.shape[1] - 2, 0))
        fy = np.clip(yy - y0, 0, 1)[:, None].astype(np.float32)
        fx = np.clip(xx - x0, 0, 1)[None].astype(np.float32)
        y1, x1 = np.minimum(y0 + 1, full.shape[0] - 1), np.minimum(x0 + 1, full.shape[1] - 1)
        rows = full[y0] * (1 - fy) + full[y1] * fy
        full = np.where(w > 0, v, rows[:, x0] * (1 - fx) + rows[:, x1] * fx)
    img[holes] = full[holes]
    img, n, _ = fill_gaps(img)  # thin gaps that run into the outside
    return img, int(holes.sum()) + n, len(levels)


# ---------- reading FITS SCI with HTTP range requests (used by the local script; the browser does it in JS) ----------
HST_MAST = set()  # HST files not on the S3 mirror yet: read from MAST (Python only, MAST has no CORS); hst_bot fills it


def s3url(fname):
    if not fname.startswith('jw'):  # HST pipeline product, e.g. jfq8jq010_drc.fits
        if fname in HST_MAST:
            return 'https://mast.stsci.edu/api/v0.1/Download/file?uri=mast:HST/product/' + fname
        obs = fname.split('_')[0]
        return f'{S3_HST}{obs[:4]}/{obs}/{fname}'
    prop, obs = fname.split('_')[0].split('-')[:2]
    return f'{S3}{prop}/L3/t/{obs}/{fname}'


# ---------- Roman (NASA): level-3 mosaic tiles (ASDF files) on the public S3 bucket ----------
# Names as STScI's, e.g. r01060_p_v01001001001001_052m38x60y36_f213_coadd.asdf. The browser reads the file layout,
# the tree text and only the science image block (lz4 chunks) by byte ranges; the WCS comes from the tree (roman_header).
# Two pipeline versions exist: 1.0.3 (pixel x east, rotation_matrix identity) and 1.2.0 (x west, [[-1, 0], [0, 1]]).
ROMAN_S3 = 'https://stpubdata.s3.amazonaws.com/roman/public/'
_ROMAN = re.compile(r'^r(\d{5})_p_v\d+_\w{6}x\d+y\d+_(f\d{3})', re.I)


def is_roman(name):
    return bool(_ROMAN.match(os.path.basename(name)))


def roman_url(name):
    base = os.path.basename(name)
    m = _ROMAN.match(base)
    return f"{ROMAN_S3}{int(m.group(1))}/L3/{re.sub(r'(_coadd)?[.]asdf$', '', base)}_coadd.asdf"


def roman_layout(tree):
    """[block index of the science image, ny, nx] from the ASDF tree text (float32, little endian)."""
    m = re.search(r'\n  data: !core/ndarray-[\d.]+\s*\n((?:    .*\n){1,8})', tree)
    if not m:
        raise ValueError('no science image in the ASDF tree')
    d = m.group(1)
    if not re.search(r'datatype: float32', d) or not re.search(r'byteorder: little', d):
        raise ValueError('unexpected data type of the Roman image')
    src, sh = re.search(r'source: (\d+)', d), re.search(r'shape: \[(\d+), (\d+)\]', d)
    return [int(src.group(1)), int(sh.group(1)), int(sh.group(2))]


def roman_header(tree, ny, nx):
    """FITS header text (TAN WCS, filter, exposure) of a level-3 tile from its ASDF tree text."""
    end = tree.find('\n  data: !core/ndarray')
    w = tree[tree.rfind('\n    wcsinfo:', 0, end):end]
    num = lambda k: float(re.search(r'\n      ' + k + r': ([-\d.eE+]+)', w).group(1))  # noqa: E731
    rot = re.search(r'rotation_matrix:\s*\n\s*- \[([-\d.eE+]+), ([-\d.eE+]+)\]\s*\n\s*- \[([-\d.eE+]+), ([-\d.eE+]+)\]', w)
    pc = [float(v) + 0.0 for v in rot.groups()] if rot else [1.0, 0.0, 0.0, 1.0]
    ps = num('pixel_scale_ref')
    h = fits.Header()
    h['NAXIS'], h['NAXIS1'], h['NAXIS2'] = 2, int(nx), int(ny)
    h['CTYPE1'], h['CTYPE2'] = 'RA---TAN', 'DEC--TAN'
    h['CRVAL1'], h['CRVAL2'] = num('ra_ref'), num('dec_ref')
    h['CRPIX1'], h['CRPIX2'] = num('x_ref') + 1, num('y_ref') + 1
    h['CDELT1'], h['CDELT2'] = ps, ps
    h['PC1_1'], h['PC1_2'], h['PC2_1'], h['PC2_2'] = pc
    h['CUNIT1'], h['CUNIT2'] = 'deg', 'deg'
    h['RADESYS'] = 'ICRS'
    h['TELESCOP'], h['INSTRUME'] = 'ROMAN', 'WFI'
    f = re.search(r'optical_element: (\w+)', tree[:end])
    if f:
        h['FILTER'] = f.group(1)
    et = re.search(r'coadd_info:[^}]*?exposure_time: ([\d.]+)', tree[:end])
    if et:
        h['EXPTIME'] = float(et.group(1))
    h['WCSNAME'] = 'ROMAN-GAIA'  # Roman's pipeline ties the mosaics to Gaia
    return h.tostring()


def _lz4_chunks(blk, raw):
    """asdf's lz4 framing: chunks of [uint32 BE length][uint32 LE raw size + LZ4 block] -> raw bytes."""
    import lz4.block
    out, p = bytearray(), 0
    while p + 4 <= len(blk) and len(out) < raw:
        n = int.from_bytes(blk[p:p + 4], 'big')
        out += lz4.block.decompress(bytes(blk[p + 4:p + 4 + n]))
        p += 4 + n
    return bytes(out)


def read_roman(fname, max_mp):
    """Local script: the science image of a Roman level-3 tile (ASDF on S3, byte ranges; needs the lz4 package for
    compressed blocks), block-averaged to max_mp -> (data, header text, factor, None). 0 = no data -> NaN."""
    url = roman_url(fname)
    MOVING[fname] = False
    with urllib.request.urlopen(urllib.request.Request(url, method='HEAD'), timeout=120) as r:
        size = int(r.headers['Content-Length'])
    tail = _get(url, max(0, size - 300000), size - 1)
    offs = [int(v) for v in re.findall(rb'^- (\d+)', tail[tail.rfind(b'#ASDF BLOCK INDEX'):], re.M)]
    tree = _get(url, 0, offs[0] - 1).decode('utf-8', 'replace')
    src, ny, nx = roman_layout(tree)
    bh = _get(url, offs[src], offs[src] + 63)
    hs = int.from_bytes(bh[4:6], 'big')
    comp = bh[10:14].rstrip(b'\0').decode()
    used, raw = int.from_bytes(bh[22:30], 'big'), int.from_bytes(bh[30:38], 'big')
    blk = _get(url, offs[src] + 6 + hs, offs[src] + 6 + hs + used - 1)
    buf = _lz4_chunks(blk, raw) if comp == 'lz4' else blk if not comp else None
    if buf is None:
        raise ValueError(f'Roman: compression {comp} not supported')
    data = np.frombuffer(buf, '<f4', ny * nx).reshape(ny, nx).astype(np.float32)
    data[~(data > 0)] = np.nan  # empty (0) and bad pixels: isolated negative values in bright areas; the sky is > 0
    f = block_factor(nx, ny, max_mp)
    return _bin_rows(data, f, -(-nx // f)), roman_header(tree, ny, nx), f, None


# ---------- Euclid (ESA): cutouts of the CDS HiPS maps (hips2fits), around the area of the other layers ----------
# Euclid has no list of weekly releases here; the page offers its images once a position is known (MocServer says which
# Euclid HiPS cover it). Names: Euclid-<release>_<band>.fits, e.g. Euclid-ERO_VIS.fits, Euclid-Q1_NISP-H.fits.
HIPS2FITS = 'https://alasky.cds.unistra.fr/hips-image-services/hips2fits'
EUCLID_NATIVE = {'VIS': 0.1, 'NISP': 0.3}  # arcsec per pixel of the Euclid mosaics; finer cutouts add no detail
EUCLID_MAX_PX = 6000  # hips2fits refuses 10000 x 10000
EUCLID = {}  # name -> [RA, Dec, radius] in degrees of the cutout, given by the page (option euclid)


def is_euclid(name):
    return os.path.basename(name).lower().startswith('euclid-')


def is_dss(name):
    """DSS2_red.fits, DSS2_blue.fits: Digitized Sky Survey 2 (whole sky, 1" per pixel), cutouts like Euclid's"""
    return os.path.basename(name).lower().startswith('dss2_')


def is_cutout(name):
    return is_euclid(name) or is_dss(name)


# releases CDS does not list yet: ESA's own HiPS maps (hips2fits reads them by URL), same as EUCLID_ESA in color_lab.html
ESA_HIPS = 'https://esdchips.esac.esa.int/Euclid/DR1/'
EUCLID_ESA = {
    'DR1W': {'VIS': 'VIS_DR1_WIDE/ESAC_P_EUC_VIS_DR1_WIDE/', 'NISP.Y': 'NIR-Y_DR1_WIDE/ESAC_P_EUC_NIR-Y_DR1_WIDE/',
             'NISP.J': 'NIR-J_DR1_WIDE/ESAC_P_EUC_NIR-J_DR1_WIDE/', 'NISP.H': 'NIR-H_DR1_WIDE/ESAC_P_EUC_NIR-H_DR1_WIDE/'},
    'DR1D': {'VIS': 'VIS_DR1_DEEP_1/ESAC_P_EUC_VIS_DR1_DEEP/', 'NISP.Y': 'NIR-Y_DR1_DEEP/ESAC_P_EUC_NIR-Y_DR1_DEEP/',
             'NISP.J': 'NIR-J_DR1_DEEP/ESAC_P_EUC_NIR-J_DR1_DEEP/', 'NISP.H': 'NIR-H_DR1_DEEP/ESAC_P_EUC_NIR-H_DR1_DEEP/'},
}


def euclid_hips(name):
    """Euclid-Q1_NISP-H.fits -> CDS/P/Euclid/Q1/NISP.H; Euclid-DR1W_VIS.fits -> URL of ESA's DR1 wide VIS map;
    DSS2_red.fits -> CDS/P/DSS2/red"""
    if is_dss(name):
        return 'CDS/P/DSS2/' + re.match(r'dss2_(red|blue)\b', os.path.basename(name), re.I)[1].lower()
    m = re.match(r'euclid-([a-z0-9]+)_(vis|nisp-[yjh])\b', os.path.basename(name), re.I)
    if not m:
        raise ValueError('not a Euclid layer name: ' + name)
    rel, band = m[1].upper(), m[2].upper().replace('-', '.')
    if rel in EUCLID_ESA:
        return ESA_HIPS + EUCLID_ESA[rel][band]
    return f'CDS/P/Euclid/{rel}/{band}'


def euclid_url(name, region, max_mp=0):
    """(hips2fits URL of a square FITS cutout, its size in pixels): centered on region [RA, Dec, radius] (degrees), as wide
    as 2 x radius, at the native pixel size of the band or coarser to stay within max_mp megapixels (0 = native)."""
    if hasattr(region, 'to_py'):
        region = region.to_py()
    ra, dec, rad = (float(v) for v in region)
    native = 1.0 if is_dss(name) else EUCLID_NATIVE['VIS' if '_vis' in name.lower() else 'NISP']
    n = int(np.ceil(2 * rad * 3600 / native))
    if max_mp:
        n = min(n, int(np.sqrt(float(max_mp) * 1e6)))
    n = max(16, min(n, EUCLID_MAX_PX))
    q = urllib.parse.urlencode(dict(hips=euclid_hips(name), ra=f'{ra:.6f}', dec=f'{dec:.6f}', fov=f'{2 * rad:.6f}',
                                    width=n, height=n, projection='TAN', format='fits'))
    return [f'{HIPS2FITS}?{q}', n]


# ESA's maps are read tile by tile (HiPS FITS tiles, 512 x 512, CORS enabled): much faster than hips2fits, which reads
# them by URL. The tiles of the order whose pixels are about as small as the cutout's are resampled (bilinear) onto the
# same TAN grid hips2fits would give. Same as euclidTiles in color_lab_worker.js.
HPX_TILE = 512
HPX_ORDER_MAX = 12  # hips_order of ESA's Euclid maps (pixels 0.1")


def hpx_pix_arcsec(p):
    """side of a HEALPix pixel at order p, arcsec"""
    return np.degrees(np.sqrt(np.pi / 3)) * 3600 / 2 ** p


def euclid_tile_plan(name, region, max_mp=0):
    """[base URL of the map, n, tile order] of a cutout of an ESA map, or None for a CDS map (hips2fits)"""
    hips = euclid_hips(name)
    if not hips.startswith('https://'):
        return None
    if hasattr(region, 'to_py'):
        region = region.to_py()
    n = euclid_url(name, region, max_mp)[1]
    d = 2 * float(region[2]) * 3600 / n
    p = HPX_ORDER_MAX + 9
    while p > 9 and hpx_pix_arcsec(p - 1) <= 1.05 * d:  # coarsest order not coarser than the cutout's pixels
        p -= 1
    return [hips, n, p - 9]


EUCLID_CLEAN_COARSE = 0.4  # arcsec, pixels of ESA's order-10 tiles


def euclid_clean_mp(name, region, max_mp):
    """megapixels of the cutouts the NISP specks are looked for in (0 = native). ESA's maps: on the grid of their 0.4"
    tiles (4 times fewer bytes than the 0.2" ones native needs) unless native gives a larger image after the block
    average to max_mp"""
    if hasattr(region, 'to_py'):
        region = region.to_py()
    if not max_mp or not euclid_hips(name).startswith('https://'):
        return 0
    mp = (2 * float(region[2]) * 3600 / EUCLID_CLEAN_COARSE) ** 2 / 1e6

    def final(m):
        n = euclid_url(name, region, m)[1]
        return -(-n // block_factor(n, n, max_mp))
    return mp if final(mp) >= final(0) else 0


def euclid_header(region, n):
    """FITS header text of the n x n TAN cutout over region [RA, Dec, radius]"""
    if hasattr(region, 'to_py'):
        region = region.to_py()
    ra, dec, rad = (float(v) for v in region)
    d = 2 * rad / n
    h = fits.Header()
    for k, v in [('NAXIS', 2), ('NAXIS1', n), ('NAXIS2', n), ('CTYPE1', 'RA---TAN'), ('CTYPE2', 'DEC--TAN'),
                 ('CRPIX1', (n + 1) / 2), ('CRPIX2', (n + 1) / 2), ('CRVAL1', ra), ('CRVAL2', dec),
                 ('CDELT1', -d), ('CDELT2', d), ('CUNIT1', 'deg'), ('CUNIT2', 'deg'), ('RADESYS', 'ICRS')]:
        h[k] = v
    return h.tostring()


def tan_radec(region, n, rows):
    """RA, Dec (degrees) of the pixel centers of the given rows (0-based) of the cutout, shape (len(rows), n)"""
    ra0, dec0, rad = (np.radians(float(v)) for v in region)
    d = 2 * rad / n
    c = (n - 1) / 2
    xi = -(np.arange(n) - c)[None, :] * d
    eta = (np.asarray(rows, float) - c)[:, None] * d
    den = np.cos(dec0) - eta * np.sin(dec0)
    ra = ra0 + np.arctan2(xi, den)
    dec = np.arctan2(np.sin(dec0) + eta * np.cos(dec0), np.hypot(xi, den))
    return np.degrees(ra) % 360, np.degrees(dec)


def hpx_face_xy(ra, dec, p):
    """continuous HEALPix nested face coordinates (face, x, y) at order p, pixel centers at integer + 0.5"""
    ns = float(2 ** p)
    z = np.sin(np.radians(dec))
    za = np.abs(z)
    tt = np.mod(np.radians(ra) / (np.pi / 2), 4.0)
    face = np.zeros(z.shape, np.int64)
    x, y = np.zeros(z.shape), np.zeros(z.shape)
    eq = za <= 2 / 3
    t1, t2 = ns * (0.5 + tt[eq]), ns * z[eq] * 0.75
    jp, jm = t1 - t2, t1 + t2
    ifp, ifm = np.floor(jp / ns).astype(np.int64), np.floor(jm / ns).astype(np.int64)
    face[eq] = np.where(ifp == ifm, ifp | 4, np.where(ifp < ifm, ifp, ifm + 8))
    x[eq], y[eq] = np.mod(jm, ns), ns - np.mod(jp, ns)
    po = ~eq
    ntt = np.minimum(3, np.floor(tt[po])).astype(np.int64)
    tp = tt[po] - ntt
    tmp = ns * np.sqrt(3 * (1 - za[po]))
    jp, jm = np.minimum(tp * tmp, ns), np.minimum((1 - tp) * tmp, ns)
    north = z[po] > 0
    face[po] = np.where(north, ntt, ntt + 8)
    x[po], y[po] = np.where(north, ns - jm, jp), np.where(north, ns - jp, jm)
    return face, x, y


def _spread_bits(v):
    """bits of v (< 2**16) to the even bits"""
    v = v.astype(np.int64) & 0xffff
    for s, m in ((8, 0x00ff00ff), (4, 0x0f0f0f0f), (2, 0x33333333), (1, 0x55555555)):
        v = (v | (v << s)) & m
    return v


def _hpx_corners(region, n, k, rows):
    """for each pixel of the rows: tile number and position in the tile (row, column of the tile's array) of its 4
    bilinear neighbours, and their weights. Tile arrays hold face pixel (x, y) at [511 - x % 512, y % 512]."""
    p = k + 9
    ns = 2 ** p
    face, x, y = hpx_face_xy(*tan_radec(region, n, rows), p)
    u, v = x - 0.5, y - 0.5
    i0, j0 = np.floor(u).astype(np.int64), np.floor(v).astype(np.int64)
    wu, wv = u - i0, v - j0
    out = []
    for di, dj, w in ((0, 0, (1 - wu) * (1 - wv)), (1, 0, wu * (1 - wv)), (0, 1, (1 - wu) * wv), (1, 1, wu * wv)):
        i, j = np.clip(i0 + di, 0, ns - 1), np.clip(j0 + dj, 0, ns - 1)
        out.append((_hpx_tile(face, i, j, k), HPX_TILE - 1 - (i & 511), j & 511, w))
    return out


def _hpx_tile(face, i, j, k):
    ns = 2 ** (k + 9)
    i, j = np.clip(i, 0, ns - 1), np.clip(j, 0, ns - 1)
    return (face << (2 * k)) + _spread_bits(i >> 9) + (_spread_bits(j >> 9) << 1)


def euclid_tile_list(region, n, k, stride=8):
    """numbers of the tiles at order k under the cutout: under a grid of every stride-th pixel, and as far around each
    point as the next point (a tile is >= 256 pixels). A few corners near the edges of a HEALPix face may be missed
    (euclid_sample_tiles tells)."""
    if hasattr(region, 'to_py'):
        region = region.to_py()
    p = k + 9
    g = np.unique(np.r_[np.arange(0, n, stride), n - 1])
    ra, dec = tan_radec(region, n, g)
    ra, dec = ra[:, g], dec[:, g]
    face, x, y = hpx_face_xy(ra, dec, p)
    m = int(np.ceil(stride * 2 * float(region[2]) * 3600 / n / hpx_pix_arcsec(p))) + 2
    i0, j0 = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
    tiles = set()
    for a in (-m, 0, m):
        for b in (-m, 0, m):
            tiles.update(np.unique(_hpx_tile(face, i0 + a, j0 + b, k)).tolist())
    return sorted(tiles)


def euclid_sample_tiles(region, n, k, tiles, step=64):
    """(the n x n cutout (float32, NaN outside the map), numbers of the tiles it needs and tiles lacks) from tiles
    {number: 512 x 512 array, or None where the map has none}"""
    out = np.full((n, n), np.nan, np.float32)
    missed = set()
    keys = np.array(sorted(tiles), np.int64)
    stack = np.full((len(keys) + 1, HPX_TILE, HPX_TILE), np.nan, np.float32)  # last: missing tile
    for i, t in enumerate(keys):
        if tiles[t] is not None:
            stack[i] = tiles[t]
    for r0 in range(0, n, step):
        rows = np.arange(r0, min(n, r0 + step))
        acc = np.zeros((len(rows), n))
        wsum = np.zeros((len(rows), n))
        for t, a, b, w in _hpx_corners(region, n, k, rows):
            idx = np.searchsorted(keys, t)
            bad = (idx >= len(keys)) | (keys[np.minimum(idx, len(keys) - 1)] != t)
            if bad.any():
                missed.update(np.unique(t[bad]).tolist())
            idx[bad] = len(keys)
            val = stack[idx, a, b]
            ok = np.isfinite(val)
            acc += np.where(ok, val * w, 0)
            wsum += np.where(ok, w, 0)
        with np.errstate(invalid='ignore', divide='ignore'):
            out[r0:r0 + len(rows)] = np.where(wsum > 0.25, acc / wsum, np.nan)
    return out, sorted(missed)


def hpx_tile_url(base, k, t):
    return f'{base}Norder{k}/Dir{t // 10000 * 10000}/Npix{t}.fits'


def _tiles_euclid(fname, region, plan):
    from concurrent.futures import ThreadPoolExecutor
    base, n, k = plan
    tl = euclid_tile_list(region, n, k)
    step(f'{short(fname)}: Euclid cutout {n}x{n} from {len(tl)} tiles of ESA\'s map ({float(region[2]) * 120:.1f}\' wide)')

    def get(t):
        try:
            with urllib.request.urlopen(hpx_tile_url(base, k, t)) as r:
                raw = r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return t, None
            raise
        with fits.open(io.BytesIO(raw)) as h:
            return t, euclid_missing(h[0].data)
    with ThreadPoolExecutor(8) as ex:
        tiles = dict(ex.map(get, tl))
        data, missed = euclid_sample_tiles(region, n, k, tiles)
        if missed:  # corners the tile list did not reach
            tiles.update(ex.map(get, missed))
            data, _ = euclid_sample_tiles(region, n, k, tiles)
    return euclid_rim(data), euclid_header(region, n)


def euclid_missing(d):
    """Euclid maps hold exactly 0 where no exposure has valid data -> NaN (before resampling, so it does not bleed)"""
    d = np.array(d, np.float32)
    d[d == 0] = np.nan
    return d


def euclid_rim(d):
    """The pixels next to missing data are too faint (0.55-0.7 of their surroundings, the next ones are right): the
    maps were resampled with the 0s in. They become missing too."""
    bad = np.isnan(d)
    if bad.any():
        d[ndimage.binary_dilation(bad, np.ones((3, 3), bool))] = np.nan
    return d


DSS_MAX_BAD = 0.01  # some DSS2 scans of CDS have no valid data in places (0, or -32768): above this fraction, the
                    # band is read from the DSS2 color map (8 bit, but complete): red = plane 0, blue = plane 2


def _fetch_dss(fname, url):
    def get(u):
        with urllib.request.urlopen(u) as r, fits.open(io.BytesIO(r.read())) as h:
            return np.array(h[0].data, np.float32), h[0].header.tostring()
    data, text = get(url)
    bad = float(np.mean(~(data > 0)))
    if bad > DSS_MAX_BAD:
        step(f'{short(fname)}: this scan is damaged here ({bad:.0%} of it): using the survey\'s color map instead')
        data, text = get(re.sub(r'DSS2(%2F|/)(red|blue)', r'DSS2\1color', url))
        data = data[2 if '_blue' in fname.lower() else 0]
    return data, text


def _fetch_euclid(fname, region, max_mp):
    plan = euclid_tile_plan(fname, region, max_mp)
    if plan:
        return _tiles_euclid(fname, region, plan)
    url, n = euclid_url(fname, region, max_mp)
    step(f'{short(fname)}: {"Sky survey" if is_dss(fname) else "Euclid"} cutout {n}x{n} from CDS hips2fits ({float(region[2]) * 120:.1f}\' wide)')
    if is_dss(fname):
        return _fetch_dss(fname, url)
    with urllib.request.urlopen(url) as r:
        raw = r.read()
    with fits.open(io.BytesIO(raw)) as h:
        return euclid_rim(euclid_missing(h[0].data)), h[0].header.tostring()


EUCLID_CLEAN = {}  # (release, region) -> {name: (cleaned native data, header text)}, local script


def read_euclid(fname, max_mp, cosmic=False):
    """Local script: the cutout of EUCLID[fname] as (data, header text, block factor, no cosmic mask). NaN outside
    Euclid's coverage. cosmic, NISP: the bands of the release are read at native resolution and cleaned together
    (euclid_specks), then block-averaged to max_mp."""
    if fname not in EUCLID:
        raise ValueError(f'no area for {fname} (option euclid)')
    region = EUCLID[fname]
    MOVING[fname] = False
    if not (cosmic and is_nisp(fname)):
        data, text = _fetch_euclid(fname, region, max_mp)
        return data, text, 1, None
    key = (os.path.basename(fname).split('_')[0].lower(), tuple(float(v) for v in region))  # release, area
    if key not in EUCLID_CLEAN:
        names, bands = [], []
        for b in 'YJH':
            n = re.sub(r'_nisp-[yjh]', f'_NISP-{b}', fname, flags=re.I)
            try:
                bands.append(_fetch_euclid(n, region, euclid_clean_mp(n, region, max_mp)))
                names.append(n)
            except Exception as e:
                step(f'{short(n)}: not read ({e})')
        datas = [d for d, _ in bands]
        if len(datas) >= 2:
            t = time.time()
            masks = euclid_specks(datas)
            datas = [fill_masked(d, m) for d, m in zip(datas, masks)]
            step(f'Euclid NISP specks (seen in one band only): ' + ', '.join(f'{short(n)} {int(m.sum())} px' for n, m in zip(names, masks)) + f', {time.time() - t:.1f}s')
        EUCLID_CLEAN.clear()
        EUCLID_CLEAN[key] = {n: (d, t_) for n, d, (_, t_) in zip(names, datas, bands)}
    if fname not in EUCLID_CLEAN[key]:
        raise IOError(f'{short(fname)}: no Euclid cutout')
    data, text = EUCLID_CLEAN[key][fname]
    ny, nx = data.shape
    f = block_factor(nx, ny, max_mp) if max_mp else 1
    return _bin_rows(data, f, -(-nx // f)), text, f, None


def is_nisp(name):
    return is_euclid(name) and '_nisp-' in os.path.basename(name).lower()


# ---------- Euclid NISP specks: hits and hot pixels left in the stacked maps, seen in one band only ----------
EUCLID_SPECK_SIG = 12.0   # a speck is this many x the local noise above its 3x3 median (faint ones are left alone)
EUCLID_OTHER_SIG = 3.0    # ... while each other band stays below max(EUCLID_OTHER_SIG, EUCLID_OTHER_FRAC x its strength)
EUCLID_OTHER_FRAC = 0.05  # in the 5x5 around it: a star shows in all bands
EUCLID_BRIGHT_PCT = 99.9  # and it is not inside a bright star of another band (flat, saturated cores)


def _speck_snr(x, b=64, size=3):
    """(x - size x size median) / local noise (MAD of that residual in b x b blocks, at least half the median block noise)."""
    good = np.isfinite(x)
    if not good.any():
        return np.zeros(x.shape, np.float32)
    core = ~ndimage.binary_dilation(~good, np.ones((3, 3), bool))  # pixels next to a hole have no fair 3x3 median
    x = np.where(good, x, np.float32(np.median(x[good])))
    r = x - ndimage.median_filter(x, size)
    ny, nx = r.shape
    py_, px_ = (-ny) % b, (-nx) % b
    a = np.pad(np.where(good, np.abs(r), np.nan), ((0, py_), (0, px_)), constant_values=np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        blk = 1.4826 * np.nanmedian(a.reshape((ny + py_) // b, b, (nx + px_) // b, b).transpose(0, 2, 1, 3).reshape((ny + py_) // b, (nx + px_) // b, -1), -1)
    blk = np.where(np.isfinite(blk), blk, np.nanmedian(blk))
    blk = np.maximum(blk, 0.5 * np.median(blk)) + 1e-12
    noise = np.repeat(np.repeat(blk, b, 0), b, 1)[:ny, :nx]
    return np.where(core, r / noise, 0).astype(np.float32)


def euclid_bright(d):
    """Level of the bright stars of a band (EUCLID_BRIGHT_PCT percentile)."""
    v = d[::4, ::4]
    v = v[np.isfinite(v)]
    return float(np.percentile(v, EUCLID_BRIGHT_PCT)) if v.size else np.inf


def euclid_specks(bands, bright=None):
    """Masks of the specks of each band, given all NISP bands of one cutout on the same grid (Y, J, H)."""
    S = [_speck_snr(d) for d in bands]
    bright = bright if bright is not None else [euclid_bright(d) for d in bands]
    near = [ndimage.maximum_filter(s, 5) for s in S]
    star = [ndimage.maximum_filter(np.where(np.isfinite(d), d, -np.inf), 9) >= p for d, p in zip(bands, bright)]
    masks = []
    for i, s in enumerate(S):
        cand = s > EUCLID_SPECK_SIG
        lim = np.maximum(EUCLID_OTHER_SIG, EUCLID_OTHER_FRAC * s)
        for j in range(len(bands)):
            if j != i:
                cand &= (near[j] < lim) & ~star[j]
        for _ in range(3):  # 2-pixel specks, streaks: neighbours that are clearly high
            g = ndimage.binary_dilation(cand, np.ones((3, 3), bool)) & (s > 2) & ~cand
            if not g.any():
                break
            cand |= g
        masks.append(cand)
    return masks


def fill_masked(d, m):
    """Masked pixels get the median of the other pixels in their 5x5 neighbourhood."""
    d = np.array(d, np.float32)
    if m.any():
        x = np.where(m, np.nan, d)
        ys, xs = np.nonzero(m)
        w = _windows(np.pad(x, 2, mode='constant', constant_values=np.nan), ys, xs, 5).reshape(len(ys), -1)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            d[ys, xs] = np.nanmedian(w, -1)
    return d


def euclid_clean_strip_buf(ny, nx, top, bottom, bright, *bufs):
    """For the browser: rows (ny, nx) of each NISP band as native float32 bytes, with `top` / `bottom` margin rows
    borrowed from the neighbouring strips; bright: euclid_bright of each band (whole cutout). Returns the cleaned
    bytes of each band without the margins, then the number of speck pixels of each."""
    if hasattr(bright, 'to_py'):
        bright = bright.to_py()
    ny, nx, top, bottom = int(ny), int(nx), int(top), int(bottom)
    bands = [np.frombuffer(b.to_py() if hasattr(b, 'to_py') else b, np.float32).reshape(ny, nx) for b in bufs]
    masks = euclid_specks(bands, [float(v) for v in bright])
    out, counts = [], []
    for d, m in zip(bands, masks):
        out.append(fill_masked(d, m)[top:ny - bottom].tobytes())
        counts.append(int(m[top:ny - bottom].sum()))
    return out + counts


def _get(url, a, b):
    req = urllib.request.Request(url, headers={'Range': f'bytes={a}-{b}'})
    with urllib.request.urlopen(req) as r:
        return r.read()


def _read_header(url, offset):
    text, pos, chunk = '', offset, 2880 * 16
    while True:
        t = _get(url, pos, pos + chunk - 1).decode('ascii', 'replace')
        for i in range(0, len(t) - 79, 80):
            card = t[i:i + 80]
            text += card
            if card[:8].strip() == 'END':
                hdr = fits.Header.fromstring(text)
                n = int(np.prod([hdr[f'NAXIS{a}'] for a in range(1, hdr['NAXIS'] + 1)])) if hdr['NAXIS'] else 0
                start = offset + int(np.ceil(len(text) / 2880)) * 2880
                return text, hdr, start, n * abs(hdr['BITPIX']) // 8
        pos += len(t)
        if len(t) < chunk:
            raise IOError('END card not found')


def is_moving(primary):
    """Moving target (comet, asteroid, planet): HST MTFLAG = T, JWST TARGTYPE = MOVING. primary: dict-like header."""
    mt = primary.get('MTFLAG', '')
    return mt is True or str(mt).strip().upper() in ('T', 'TRUE') or str(primary.get('TARGTYPE', '')).strip().upper() == 'MOVING'


def set_moving(name, flag):
    MOVING[name] = bool(flag)


def block_factor(nx, ny, max_mp):
    return 1 if not max_mp else max(1, int(np.ceil(np.sqrt(nx * ny / (max_mp * 1e6)))))


def _windows(xp, ys, xs, k):
    """(n, k, k) windows of the padded image xp (pad k // 2) centred at pixels (ys, xs) of the unpadded image.
    Gathered by index, not by a sliding-window view of the whole image, which can exceed the 2 GB array limit
    of the browser's 32-bit Python even though it is only a view."""
    o = np.arange(k)
    return xp[ys[:, None, None] + o[None, :, None], xs[:, None, None] + o[None, None, :]]


def _median_at(x, ys, xs, k, xp=None):
    """k x k median at pixels (ys, xs) of x (edge-padded; xp: x already padded by k // 2)."""
    xp = np.pad(x, k // 2, mode='edge') if xp is None else xp
    return np.median(_windows(xp, ys, xs, k).reshape(len(ys), -1), -1)

def cosmic_mask(d, sig=5.0, objlim=3.0, b=32, grow=3):
    """Boolean mask of cosmic-ray hits (dots and short streaks), a simplified L.A.Cosmic (van Dokkum 2001), meant for
    full-resolution data, where a hit is much sharper than a star: a pixel is a hit when it is sig x the local noise
    above the 5x5 median AND much sharper than the fine structure of real sources (med3 - med7 of med3), which keeps
    stars and nebula detail. Fast: candidates come from a 5x5 box mean, the median and the fine-structure test are
    computed at the candidates only. Hits grow (up to `grow` pixels) into neighbours that are also clearly high.
    0 and NaN are no data (HST drizzled products)."""
    d = np.asarray(d, np.float32)
    good = np.isfinite(d) & (d != 0)
    mask = np.zeros(d.shape, bool)
    if good.sum() < 100:
        return mask
    x = np.where(good, d, np.float32(np.median(d[good])))
    ny, nx = x.shape
    r0 = x - ndimage.uniform_filter(x, 5)
    py_, px_ = (-ny) % b, (-nx) % b
    r = np.pad(np.abs(r0), ((0, py_), (0, px_)), mode='edge').reshape((ny + py_) // b, b, (nx + px_) // b, b)
    blk = 1.4826 * np.median(r.transpose(0, 2, 1, 3).reshape(r.shape[0], r.shape[2], -1), -1)
    noise = ndimage.zoom(blk, b, order=1, grid_mode=True, mode='nearest')[:ny, :nx] if blk.size > 1 else np.full(x.shape, blk.item(), np.float32)
    if noise.shape != x.shape:
        noise = np.pad(noise, ((0, ny - noise.shape[0]), (0, nx - noise.shape[1])), mode='edge')
    noise = np.maximum(noise, 1.4826 * np.median(np.abs(r0[good])) + 1e-12)
    ys, xs = np.nonzero(good & (r0 > 0.8 * sig * noise))
    if not len(ys):
        return mask
    res = x[ys, xs] - _median_at(x, ys, xs, 5)
    n = noise[ys, xs]
    ok = res > sig * n
    ys, xs, res, n = ys[ok], xs[ok], res[ok], n[ok]
    if not len(ys):
        return mask
    xp9 = np.pad(x, 4, mode='edge')
    fine = np.empty(len(ys), np.float32)
    for i in range(0, len(ys), 20000):  # batches: 441 values per candidate
        w = _windows(xp9, ys[i:i + 20000], xs[i:i + 20000], 9)
        m3 = np.median(_swv(w, (3, 3), axis=(1, 2)).reshape(len(w), 7, 7, 9), -1)
        fine[i:i + 20000] = m3[:, 3, 3] - np.median(m3.reshape(len(w), -1), -1)
    fine = np.maximum(fine, 0.1 * n)
    keep = res / fine > objlim
    mask[ys[keep], xs[keep]] = True
    # grow along streaks: neighbours clearly above the 5x5 median of the pixels not yet flagged, up to `grow` times
    for _ in range(grow):
        gy, gx = np.nonzero(ndimage.binary_dilation(mask, np.ones((3, 3), bool)) & ~mask & good)
        if not len(gy):
            break
        w = _windows(np.pad(np.where(mask, np.nan, x), 2, mode='edge'), gy, gx, 5).reshape(len(gy), -1)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            hit = x[gy, gx] - np.nanmedian(w, -1) > 2 * noise[gy, gx]
        if not hit.any():
            break
        mask[gy[hit], gx[hit]] = True
    return mask


def clean_strip(d, top=0, bottom=0):
    """Remove cosmic-ray hits from full-resolution rows. d: rows including `top` and `bottom` margin rows borrowed
    from the neighbouring strips (so hits at the strip edges are judged with their neighbours). Hits get the median
    of the other pixels in their 5x5 neighbourhood. Returns (cleaned rows, hit mask) without the margins."""
    d = np.array(d, np.float32)
    m = cosmic_mask(d)
    if m.any():
        x = np.where(m | (d == 0), np.nan, d)
        ys, xs = np.nonzero(m)
        w = _windows(np.pad(x, 2, mode='constant', constant_values=np.nan), ys, xs, 5).reshape(len(ys), -1)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            d[ys, xs] = np.nanmedian(w, -1)  # NaN if all 25 are hits or no data
    b = d.shape[0] - bottom
    return d[top:b], m[top:b]


def clean_strip_buf(buf, ny, nx, top=0, bottom=0):
    """For the browser: buf = native float32 rows (ny, nx) as bytes / Uint8Array. Returns (cleaned float32 bytes,
    uint8 mask bytes, number of hit pixels), without the margin rows."""
    if hasattr(buf, 'to_py'):
        buf = buf.to_py()
    d = np.frombuffer(buf, np.float32).reshape(int(ny), int(nx))
    c, m = clean_strip(d, int(top), int(bottom))
    return c.tobytes(), m.astype(np.uint8).tobytes(), int(m.sum())


def skip_cosmic_text(name, header_text, detector=''):
    """skip_cosmic from the SCI header text and the primary header's DETECTOR (for the browser): '' = clean it."""
    return skip_cosmic(name, fits.Header.fromstring(header_text), detector) or ''


CR_MARGIN = 8  # rows borrowed from the neighbouring strips when cleaning a strip (the tests look 4 px away)


def _bin_rows(rows, f, ox):
    """nan-mean of f x f blocks of full-resolution rows (the last block row / column may be partial)."""
    if f == 1:
        return rows
    pad = np.full((-(-rows.shape[0] // f) * f, ox * f), np.nan, np.float32)
    pad[:rows.shape[0], :rows.shape[1]] = rows
    pad = pad.reshape(pad.shape[0] // f, f, ox, f)
    valid = ~np.isnan(pad)
    cnt = valid.sum(axis=(1, 3))
    tot = np.where(valid, pad, 0).sum(axis=(1, 3), dtype=np.float64)
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(cnt > 0, tot / np.maximum(cnt, 1), np.nan).astype(np.float32)


def no_data_from_weight(name, detector):
    """HST photon-counting detectors (ACS/SBC, STIS MAMA): a pixel can be 0 counts, so missing data is read from WHT."""
    return not os.path.basename(name).lower().startswith('jw') and str(detector).strip().upper() in MAMA


LOW_WEIGHT = 0.5  # photon counting: pixels below this fraction of the median weight are mostly 0 counts (biased)


def no_data(name, rows, wht=None):
    """Full-resolution HST rows with missing data as NaN: when the weight map is given (photon-counting detectors,
    where 0 counts is real), weight below LOW_WEIGHT x its median (dead rows and the frame edge, where a pixel is
    0 counts far more often than elsewhere); else exactly 0 (drizzle writes 0 where no exposure had data).
    JWST as is."""
    if os.path.basename(name).lower().startswith('jw'):
        return rows
    rows = np.array(rows, np.float32)
    if wht is not None:
        pos = wht[wht > 0]
        rows[~(wht >= LOW_WEIGHT * (np.median(pos) if pos.size else 0)) | (wht <= 0)] = np.nan
    else:
        rows[rows == 0] = np.nan
    return rows


def read_sci(fname, max_mp, cosmic=False):
    """Download only the SCI extension and block-average it (nan-mean). cosmic: remove specks (cosmic-ray hits,
    hot pixels) at full resolution, strip by strip, before the block-average (where a hit is still much sharper than a star), unless
    the header says the image needs none (skip_cosmic). HST pixels without data (dead rows, bad columns: weight 0
    in the drizzled product) are NaN before the block-average, so they leave no dark lines (no_data).
    Returns data, header text, factor, hit mask (fraction of hit pixels in each block, on the same grid as data;
    None when not cleaned)."""
    if is_cutout(fname):
        return read_euclid(fname, max_mp, cosmic)
    if is_roman(fname):
        return read_roman(fname, max_mp)
    url = s3url(fname)
    off = 0
    for ext in range(6):
        text, hdr, start, size = _read_header(url, off)
        if ext == 0:
            MOVING[fname] = is_moving(hdr)
            detector = str(hdr.get('DETECTOR', '') or '')
        if ext > 0 and hdr.get('EXTNAME', '').strip() == 'SCI':
            break
        off = start + int(np.ceil(size / 2880)) * 2880
    else:
        raise IOError('no SCI extension in ' + fname)
    nx, ny = hdr['NAXIS1'], hdr['NAXIS2']
    f = block_factor(nx, ny, max_mp)
    ox, oy = -(-nx // f), -(-ny // f)
    out = np.empty((oy, ox), np.float32)
    wht = None
    if no_data_from_weight(fname, detector):  # zeros are real here: the weight map tells where data is missing
        wtext, whdr, wstart, wsize = _read_header(url, start + int(np.ceil(size / 2880)) * 2880)
        if whdr.get('EXTNAME', '').strip() == 'WHT' and (whdr['NAXIS1'], whdr['NAXIS2'], whdr['BITPIX']) == (nx, ny, -32):
            wht = wstart
            step(f'{short(fname)}: {detector.strip()} counts photons, zeros are real: reading the weight map (WHT, {wsize / 2 ** 20:.0f} MB) for missing data')
    why = skip_cosmic(fname, hdr, detector) if cosmic else 'off'
    if cosmic and why != 'JWST' and why:
        step(f'{short(fname)}: no speck removal ({why})')
    clean = not why
    mask = np.zeros((oy, ox), np.float32) if clean else None
    hits, tc = 0, 0.0
    rows = max(f, (32 * 2 ** 20 // (nx * 4)) // f * f)
    step(f'{short(fname)}: downloading SCI {nx}x{ny} ({size / 2 ** 20:.0f} MB), block-average /{f} -> {ox}x{oy}')
    for y0 in range(0, ny, rows):
        y1 = min(ny, y0 + rows)
        a, b = (max(0, y0 - CR_MARGIN), min(ny, y1 + CR_MARGIN)) if clean else (y0, y1)
        strip = np.frombuffer(_get(url, start + a * nx * 4, start + b * nx * 4 - 1), '>f4').reshape(b - a, nx)
        w = None if wht is None else np.frombuffer(_get(url, wht + a * nx * 4, wht + b * nx * 4 - 1), '>f4').reshape(b - a, nx)
        strip = no_data(fname, strip, w)
        if clean:
            t = time.time()
            strip, m = clean_strip(strip, y0 - a, b - y1)
            hits += int(m.sum())
            tc += time.time() - t
            mask[y0 // f:y0 // f + -(-(y1 - y0) // f)] = _bin_rows(m.astype(np.float32), f, ox)
        out[y0 // f:y0 // f + -(-(y1 - y0) // f)] = _bin_rows(strip.astype(np.float32), f, ox)
    if clean:
        step(f'{short(fname)}: removed specks (cosmic rays, hot pixels) at full resolution, {hits} pixels ({hits / (nx * ny) * 100:.2f}%), {tc:.1f}s')
    return out, text, f, mask


# ---------- layers ----------
def binned_wcs(header_text, factor):
    """WCS for an image block-averaged by `factor` (new pixel = mean of factor x factor old pixels)."""
    hdr = fits.Header.fromstring(header_text)
    wcs = WCS(hdr, naxis=2)
    if factor > 1:
        # 1-based: old = (new - 1) * f + (f + 1) / 2
        wcs.wcs.crpix = (wcs.wcs.crpix - (factor + 1) / 2) / factor + 1
        if wcs.wcs.has_cd():
            wcs.wcs.cd = wcs.wcs.cd * factor
        else:
            wcs.wcs.cdelt = wcs.wcs.cdelt * factor
        wcs.wcs.set()
    return wcs


def add_layer(name, buf, ny, nx, header_text, factor, fill=True, mask=None, bg=True):
    """buf: bytes-like (or Pyodide JsProxy of a Uint8Array) of native float32, row-major (ny, nx).
    mask: same layout, fraction of cosmic-ray pixels per block (None = not cleaned)."""
    if hasattr(buf, 'to_py'):
        buf = buf.to_py()
    data = np.frombuffer(buf, dtype=np.float32).reshape(int(ny), int(nx)).copy()
    if mask is not None:
        if hasattr(mask, 'to_py'):
            mask = mask.to_py()
        mask = np.frombuffer(mask, dtype=np.float32).reshape(int(ny), int(nx)).copy()
    _add(name, data, header_text, int(factor), fill, mask, bg_mode(bg))
    return data.nbytes


MAMA = ('SBC', 'FUV-MAMA', 'NUV-MAMA')  # photon-counting UV detectors (ACS/SBC, STIS): no cosmic-ray hits


def skip_cosmic(name, hdr, detector=''):
    """Why an image gets no speck removal (cosmic rays, hot pixels; None = clean it), from its headers:
    JWST i2d products are already clean; on IR detectors (WFC3/IR, NICMOS) the pixels are large for the star image,
    so star cores are as sharp as specks (and the pipeline already rejects hits); photon-counting MAMA detectors
    (ACS/SBC, STIS; detector: DETECTOR of the primary header) have no hits, and their single-photon noise peaks
    would be flattened, darkening faint light. Optical / UV CCD images are cleaned also when drizzled from several
    exposures: specks remain where only one exposure covers (edges, chip gaps), and at full resolution the
    well-covered stars and clusters are left alone."""
    base = os.path.basename(name).lower()
    if base.startswith('jw'):
        return 'JWST'
    if is_euclid(name):
        return 'Euclid'
    if is_dss(name):
        return 'photographic plates'
    if is_roman(name):
        return 'Roman'
    try:
        scale = 3600 * float(np.hypot(hdr.get('CD1_1', 0), hdr.get('CD2_1', 0)))
    except (TypeError, ValueError):
        scale = 0
    detector = str(detector or hdr.get('DETECTOR', '') or '').strip().upper()
    if detector in MAMA:
        return f'{detector}: photon counting, no specks'
    if base.startswith('n') or detector == 'IR' or (base.startswith('i') and scale > 0.1):
        return 'infrared: star cores are as sharp as specks'
    return None


# ---------- low spatial frequency background (MIRI), same as astro_utils.smooth_background ----------
# block size in arcsec per MIRI filter; None = leave the filter as is. Long wavelengths carry smooth washes
# (tile offsets, thermal background) that tint whole regions, e.g. NGC-300 F2100W, SN-2008S F1500W.
MIRI_BG_ARCSEC = {'f560w': None, 'f770w': None, 'f1000w': 60, 'f1130w': 60, 'f1280w': 60,
                  'f1500w': 30, 'f1800w': 30, 'f2100w': 30, 'f2550w': 30}


def smooth_background(img, block, prct=20):
    """Per block of block x block pixels the prct percentile of its finite pixels (the sky floor between structures,
    so bright nebulae are not taken as background), empty blocks filled from neighbours, 3x3 median, then
    interpolated and smoothed back to the image size."""
    block = max(int(block), 2)
    ny, nx = img.shape
    by, bx = -(-ny // block), -(-nx // block)
    pad = np.full((by * block, bx * block), np.nan, np.float32)
    pad[:ny, :nx] = img
    blocks = pad.reshape(by, block, bx, block).transpose(0, 2, 1, 3).reshape(by, bx, -1)
    good = np.isfinite(blocks).mean(-1) > 0.3
    if not good.any():
        return np.zeros(img.shape, np.float32)
    grid = np.full((by, bx), np.nan, np.float32)
    grid[good] = np.nanpercentile(blocks[good], prct, axis=-1)
    del pad, blocks
    for _ in range(by + bx):
        miss = np.isnan(grid)
        if not miss.any():
            break
        p = np.pad(grid, 1, constant_values=np.nan)
        nb = np.stack([p[:-2, 1:-1], p[2:, 1:-1], p[1:-1, :-2], p[1:-1, 2:]])
        with np.errstate(all='ignore'):
            grid[miss] = np.nanmean(nb, 0)[miss]
    grid = ndimage.median_filter(grid, 3, mode='nearest')
    bg = ndimage.zoom(grid, block, order=1, mode='nearest')[:ny, :nx]
    return ndimage.gaussian_filter(bg, block / 2, mode='nearest').astype(np.float32)


MOSAIC_ARCSEC = 250  # footprint larger than this (MIRI imager field ~74" x 113"): a mosaic of many tiles
MOSAIC_BLOCK_PX = 470  # sky-floor block for mosaics, in pixels of the original data (~52" at MIRI 0.11"/px)


def wide_background(img, block, prct=20):
    """Large mosaics: the many tiles average the detector wash into a broad rise (e.g. NGC-300 F2100W, bottom right).
    Sky floor (prct percentile) per block of block x block pixels (large, so a nebula never fills a whole block),
    NaN-aware Gaussian of 1 block over the block grid (empty blocks filled from neighbours), bilinear between block
    centres back to full size, Gaussian of block / 2. Contains no structure smaller than about a block."""
    ny, nx = img.shape
    block = max(int(block), 4)
    by, bx = -(-ny // block), -(-nx // block)
    pad = np.full((by * block, bx * block), np.nan, np.float32)
    pad[:ny, :nx] = img
    blocks = pad.reshape(by, block, bx, block).transpose(0, 2, 1, 3).reshape(by, bx, -1)
    good = np.isfinite(blocks).mean(-1) > 0.3
    if not good.any():
        return np.zeros(img.shape, np.float32)
    grid = np.zeros((by, bx), np.float32)
    grid[good] = np.nanpercentile(blocks[good], prct, axis=-1)
    del pad, blocks
    with np.errstate(all='ignore'):
        sm = ndimage.gaussian_filter(grid, 1, mode='constant') / np.maximum(ndimage.gaussian_filter(good.astype(np.float32), 1, mode='constant'), 1e-6)
    cy = (np.arange(ny, dtype=np.float32) + 0.5) / block - 0.5
    cx = (np.arange(nx, dtype=np.float32) + 0.5) / block - 0.5
    bg = np.empty((ny, nx), np.float32)
    for y0 in range(0, ny, 256):  # in strips, to keep the coordinate arrays small
        yy, xx = np.meshgrid(cy[y0:y0 + 256], cx, indexing='ij')
        bg[y0:y0 + 256] = ndimage.map_coordinates(sm, [yy, xx], order=1, mode='nearest')
    return ndimage.gaussian_filter(bg, block / 2, mode='nearest').astype(np.float32)


def miri_background(img, block, pixscale_arcsec, factor=1):
    """Background to subtract from a MIRI image (zeros outside the footprint as NaN): for large mosaics
    wide_background with MOSAIC_BLOCK_PX original pixels (divided by the resize factor, so the same sky area at any
    size), otherwise smooth_background(block). Returns (background, description)."""
    fin = np.isfinite(img)
    ys, xs = np.nonzero(fin.any(1))[0], np.nonzero(fin.any(0))[0]
    extent = (max(ys[-1] - ys[0], xs[-1] - xs[0]) + 1) * pixscale_arcsec if len(ys) else 0
    if extent > MOSAIC_ARCSEC:
        b = max(4, int(round(MOSAIC_BLOCK_PX / max(float(factor), 1e-6))))
        return wide_background(img, b), f'mosaic {extent / 60:.1f}\', {b} px blocks ({b * pixscale_arcsec:.0f}")'
    return smooth_background(img, block), f'{block} px blocks'


# ---------- rows x columns wash (MIRI single pointings, e.g. Pa30) ----------
# In single pointings the long-wavelength wash is fixed to the detector: a bulge rising toward the bottom edge,
# stronger on one side. Along the image rows and columns (i2d of a single pointing keeps the detector orientation)
# it is close to a product a(y) b(x). Fitted to the sky floor (ROWCOL_PRCT percentile in cells of ROWCOL_CELL_PX
# original pixels), two such products, each profile smoothed over two cells, per piece of the footprint.
ROWCOL_CELL_PX = 16
ROWCOL_PRCT = 30


def rowcol_piece(x, cell, rank=2, sm=2.0, iters=30, clip=3.0, clip_rounds=3):
    """Background of one footprint piece (NaN outside): low-rank fit to its sky floor, minus the floor of the
    cleanest rows (lowest 15% of row medians), so the clean part is left as it is."""
    ny, nx = x.shape
    by, bx = -(-ny // cell), -(-nx // cell)
    pad = np.full((by * cell, bx * cell), np.nan, np.float32)
    pad[:ny, :nx] = x
    b = pad.reshape(by, cell, bx, cell).transpose(0, 2, 1, 3).reshape(by, bx, -1)
    ok = np.isfinite(b).mean(-1) > 0.5
    if ok.sum() < 4 * rank:
        return np.zeros_like(x, np.float32)
    G = np.full((by, bx), np.nan, np.float32)
    G[ok] = np.nanpercentile(b[ok], ROWCOL_PRCT, axis=-1)
    rowm = np.nanmedian(G, 1)
    v = rowm[np.isfinite(rowm)]
    G -= np.median(v[v <= np.percentile(v, 15)])
    rows, cols = np.isfinite(G).any(1), np.isfinite(G).any(0)
    Z = G[rows][:, cols]
    empty = np.isnan(Z)
    # cells of sources (a bright star's halo, a knot of nebula) stand above their neighbours both along the row and
    # along the column; the wash rises smoothly along one of them at a time. They are left out of the fit.
    w = 9
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        Zf = np.where(empty, np.nanmedian(Z), Z)
        dx = Z - ndimage.median_filter(Zf, size=(1, w), mode='nearest')
        dy = Z - ndimage.median_filter(Zf, size=(w, 1), mode='nearest')
        sx = 1.4826 * np.nanmedian(np.abs(dx - np.nanmedian(dx)))
        sy = 1.4826 * np.nanmedian(np.abs(dy - np.nanmedian(dy)))
    src = (dx > clip * sx) & (dy > clip * sy)
    src = ndimage.binary_dilation(src, iterations=1) & ~empty
    if (~(empty | src)).sum() >= 4 * rank:
        empty = empty | src
    miss = empty.copy()
    k = min(rank, *Z.shape)
    for _ in range(clip_rounds + 1):
        F = np.where(miss, np.nanmedian(np.where(miss, np.nan, Z), 1, keepdims=True), Z)
        F = np.where(np.isnan(F), np.nanmedian(Z), F)
        for _ in range(iters):  # fill the empty (and clipped) cells from the fit itself
            U, S, Vt = np.linalg.svd(F, full_matrices=False)
            F = np.where(miss, (U[:, :k] * S[:k]) @ Vt[:k], Z)
        fit = (U[:, :k] * S[:k]) @ Vt[:k]
        r = np.where(empty, np.nan, Z - fit)
        sig = 1.4826 * np.nanmedian(np.abs(r[~miss] - np.nanmedian(r[~miss])))
        # cells well above the fit hold sources (a bright star's halo, a knot of nebula): left out, so two crossing
        # peaks of the row and column profiles cannot model them
        new = empty | (r > clip * sig)
        if (new == miss).all():
            break
        miss = new
    U, S, Vt = np.linalg.svd(F, full_matrices=False)
    a = ndimage.gaussian_filter1d(U[:, :k] * S[:k], sm, axis=0, mode='nearest')
    c = ndimage.gaussian_filter1d(Vt[:k], sm, axis=1, mode='nearest')
    full = np.zeros((by, bx), np.float32)
    full[np.ix_(rows, cols)] = a @ c
    yy, xx = np.meshgrid((np.arange(ny, dtype=np.float32) + 0.5) / cell - 0.5,
                         (np.arange(nx, dtype=np.float32) + 0.5) / cell - 0.5, indexing='ij')
    return ndimage.map_coordinates(full, [yy, xx], order=1, mode='nearest').astype(np.float32)


def rowcol_background(img, factor=1):
    """Rows x columns wash of a MIRI image (NaN outside the footprint), each footprint piece on its own
    (main imager, Lyot tile). Cells of ROWCOL_CELL_PX original pixels, divided by the resize factor.
    Returns (background, description)."""
    cell = max(4, int(round(ROWCOL_CELL_PX / max(float(factor), 1e-6))))
    fin = np.isfinite(img)
    lab, n = ndimage.label(fin)
    bg = np.zeros(img.shape, np.float32)
    for i, sl in enumerate(ndimage.find_objects(lab), 1):
        m = lab[sl] == i
        if m.sum() < 64 * cell * cell:
            continue
        bg[sl][m] = rowcol_piece(np.where(m, img[sl], np.nan), cell)[m]
    return bg, f'rows × columns, {cell} px cells'


BG_MODES = ('auto', 'smooth', 'rowcol', 'expo', 'off')


def bg_mode(bg):
    """MIRI background choice: True/'auto' (smooth gradient; sky floor in big blocks for large mosaics),
    'smooth' (the same), 'rowcol' (rows x columns wash), 'expo' (per exposure, from the cal files: done before _add,
    see expo_local / the worker's expoBackground), False/'off'/None."""
    if bg is True:
        return 'auto'
    if not bg:
        return 'off'
    bg = str(bg).lower()
    return bg if bg in BG_MODES else 'auto'


def miri_bg_arcsec(name):
    """Block size (arcsec) for a MIRI image name (…_miri_f2100w_…), None when the filter needs no subtraction."""
    m = re.search(r'_miri_(?:[a-z0-9]+-)?(f\d+[wcm])', os.path.basename(name).lower())
    return MIRI_BG_ARCSEC.get(m.group(1)) if m else None


# ---------- MIRI background per exposure (cal files of the exposures listed in the i2d HDRTAB) ----------
# The glow is fixed to the detector and each exposure has its own sky level (e.g. WR140 F2100W: the coronagraph
# corner of the detector 1 unit above the rest, exposures 1 unit apart), while the sky moves between dithers. So:
#   sources masked on the layer (smoothed excess over a broad floor, grown), mask carried to each exposure's detector;
#   >= EXPO_MIN_TEMPLATE exposures: detector template = median over exposures of (sky - its level), trusted where at
#   least a third of them see sky, gaps filled smoothly; each exposure's model = template + its own level.
#   fewer exposures (one dither pair), or dithers too small for the sky to move off the glow: rows x columns of each
#   exposure on its own detector.
# The models are carried to the layer grid by WCS and averaged where exposures overlap (as in the mosaic), then
# subtracted, keeping the overall level. Nothing is fitted to the sky itself, so halos and nebulae stay.
EXPO_MIN_TEMPLATE = 4
EXPO_MIN_DITHER_PX = 64  # template only when the exposures spread over this many detector pixels (Pa30-4: 10 px)
EXPO = {}
# full-frame MIRI imager (1032 columns): the imager and the coronagraph (Lyot) corner, detector rows/columns
EXPO_PIECES = ((8, 1016, 361, 1024), (752, 1016, 11, 276))


def _noise(x):
    return 1.4826 * np.nanmedian(np.abs(np.diff(x, axis=1))) / np.sqrt(2)


def expo_start(name, buf, ny, nx, header_text, factor):
    """Layer (binned data, holes NaN) whose background is fitted per exposure: keeps its grid and source mask."""
    EXPO.clear()
    if hasattr(buf, 'to_py'):
        buf = buf.to_py()
    d = np.frombuffer(buf, dtype=np.float32).reshape(int(ny), int(nx)) if not isinstance(buf, np.ndarray) else buf
    d = np.where(d == 0, np.nan, d).astype(np.float32)
    f = max(int(factor), 1)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        fl = smooth_background(d, max(8, int(round(120 / f))))
        r = ndimage.gaussian_filter(np.nan_to_num(d - fl), max(1.0, 3.0 / f))
        src = r > 1.5 * _noise(d)
    src = ndimage.binary_dilation(src, iterations=max(2, int(round(6 / f))))
    EXPO.update(name=name, wcs=binned_wcs(header_text, f), shape=d.shape, mask=src | ~np.isfinite(d), exp=[])
    return float(src[np.isfinite(d)].mean()) if np.isfinite(d).any() else 0.0


def _layer_to_det(wcs_det, shape, step=8):
    """Detector coordinates (2x2-binned detector pixels) of every layer pixel, from a coarse grid."""
    ny, nx = shape
    gy = np.arange(0, ny + step, step, dtype=np.float64); gx = np.arange(0, nx + step, step, dtype=np.float64)
    GX, GY = np.meshgrid(gx, gy)
    ra, dec = EXPO['wcs'].wcs_pix2world(GX, GY, 0)
    try:
        x, y = wcs_det.all_world2pix(ra, dec, 0, quiet=True)
    except Exception:
        x, y = wcs_det.wcs_world2pix(ra, dec, 0)
    x, y = (x - 0.5) / 2, (y - 0.5) / 2
    out = []
    for c in (y, x):
        full = np.empty(shape, np.float32)
        for y0 in range(0, ny, 512):
            yy, xx = np.mgrid[y0:min(ny, y0 + 512), 0:nx].astype(np.float32)
            full[y0:y0 + 512] = ndimage.map_coordinates(c, [yy / step, xx / step], order=1, mode='nearest')
        out.append(full)
    return out


def expo_add(base, cal_sci_header_text, sci_buf):
    """One exposure: its cal SCI (big-endian float32), binned 2x2 on the detector, sources masked from the layer."""
    if hasattr(sci_buf, 'to_py'):
        sci_buf = sci_buf.to_py()
    hdr = fits.Header.fromstring(cal_sci_header_text)
    nx, ny = int(hdr['NAXIS1']), int(hdr['NAXIS2'])
    s = np.frombuffer(bytes(sci_buf), '>f4').reshape(ny, nx).astype(np.float32)
    s = np.where(s == 0, np.nan, s)
    if nx == 1032:
        keep = np.zeros(s.shape, bool)
        for a, b, c, e in EXPO_PIECES:
            keep[a:b, c:e] = True
        s[~keep] = np.nan
    s = s[:ny // 2 * 2, :nx // 2 * 2]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        s = np.nanmean(s.reshape(ny // 2, 2, nx // 2, 2), axis=(1, 3)).astype(np.float32)
    wd = WCS(hdr, naxis=2)
    # source mask of the layer, seen from the detector: detector -> layer coordinates on a coarse grid
    step_, (by, bx) = 8, s.shape
    gy = np.arange(0, by + step_, step_, dtype=np.float64); gx = np.arange(0, bx + step_, step_, dtype=np.float64)
    GX, GY = np.meshgrid(gx, gy)
    ra, dec = wd.all_pix2world(GX * 2 + 0.5, GY * 2 + 0.5, 0)
    lx, ly = EXPO['wcs'].wcs_world2pix(ra, dec, 0)
    yy, xx = np.mgrid[0:by, 0:bx].astype(np.float32)
    fy = ndimage.map_coordinates(ly, [yy / step_, xx / step_], order=1, mode='nearest')
    fx = ndimage.map_coordinates(lx, [yy / step_, xx / step_], order=1, mode='nearest')
    m = ndimage.map_coordinates(EXPO['mask'].astype(np.float32), [fy, fx], order=0, cval=1) > 0
    centre = wd.all_pix2world([[nx / 2, ny / 2]], 0)[0]
    EXPO['exp'].append(dict(base=base, wcs=wd, s=s, sky=np.where(m, np.nan, s), centre=centre))
    return len(EXPO['exp'])


def _fill_smooth(T, inside):
    """NaN cells of T inside `inside` filled from their surroundings (NaN-aware Gaussians, widening)."""
    ok = np.isfinite(T)
    Tf = np.where(ok, T, 0).astype(np.float32)
    w = ok.astype(np.float32)
    for sg in (2, 6, 20, 60):
        miss = inside & (w == 0)
        if not miss.any():
            break
        num = ndimage.gaussian_filter(Tf * w, sg); den = ndimage.gaussian_filter(w, sg)
        good = miss & (den > 0.05)
        Tf[good] = num[good] / den[good]; w[good] = 1
    return np.where(inside & (w > 0), Tf, np.nan)


def _det_pieces(s):
    """Footprint pieces of a binned exposure (bad pixels inside included)."""
    fin = np.isfinite(s)
    return ndimage.binary_fill_holes(ndimage.binary_closing(fin, iterations=2)) & ndimage.binary_dilation(fin, iterations=2)


def expo_models():
    """Per-exposure background models on the binned detector. Returns (models, description)."""
    ex = EXPO['exp']
    n = len(ex)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        spread = 0.0
        if n > 1:  # largest distance between the exposures' centres, in detector pixels of the first
            x, y = ex[0]['wcs'].all_world2pix(np.array([e['centre'] for e in ex]), 0).T
            spread = float(np.hypot(x[:, None] - x[None], y[:, None] - y[None]).max())
        if n >= EXPO_MIN_TEMPLATE and spread >= EXPO_MIN_DITHER_PX:
            lev = np.array([np.nanmedian(e['sky']) for e in ex])
            for _ in range(3):
                stk = np.stack([e['sky'] - l for e, l in zip(ex, lev)])
                T = np.nanmedian(stk, 0)
                lev = np.array([np.nanmedian(e['sky'] - T) for e in ex])
            T[np.isfinite(stk).sum(0) < max(EXPO_MIN_TEMPLATE, n // 3)] = np.nan
            del stk
            inside = np.zeros(T.shape, bool)
            for e in ex:
                inside |= _det_pieces(e['s'])
            known = np.isfinite(T) & inside
            cover = known.sum() / max(inside.sum(), 1)
            T = ndimage.median_filter(np.where(known, T, np.nanmedian(T)), 3)
            # where every exposure saw a source (few or small dithers, a nebula filling the field): rows x columns
            # of the template, which carries the glow's shape across the gap, shifted onto the template around it
            fit = np.full(T.shape, np.nan, np.float32)
            lab, k = ndimage.label(inside)
            for i, sl in enumerate(ndimage.find_objects(lab), 1):
                m = lab[sl] == i
                if m.sum() < 64 * 64:
                    continue
                x = np.where(m & known[sl], T[sl], np.nan)
                if np.isfinite(x).sum() < 16 * 64:
                    continue
                f_ = rowcol_piece(x, 8)
                f_ += np.nanmedian(x - f_)
                fit[sl][m] = f_[m]
            T = np.where(known, T, fit)
            T = _fill_smooth(T, inside)
            return [(T + l, e['wcs']) for e, l in zip(ex, lev)], f'detector template from {n} exposures ({100 * cover:.0f}% seen as sky) + a level each (spread {np.ptp(lev):.3g})'
        models = []
        for e in ex:
            piece = _det_pieces(e['s'])
            bg, _ = rowcol_background(e['s'], 2)
            bg = np.where(np.isfinite(e['s']), bg, np.nan)
            models.append((_fill_smooth(bg, piece), e['wcs']))
        return models, f'rows × columns on the detector of each of {n} exposures, {spread:.0f} px apart'


def expo_finish(buf, ny, nx):
    """Subtract the per-exposure background from the layer (binned data). Returns (data bytes, description)."""
    if hasattr(buf, 'to_py'):
        buf = buf.to_py()
    data = np.frombuffer(buf, dtype=np.float32).reshape(int(ny), int(nx)).copy() if not isinstance(buf, np.ndarray) else buf.copy()
    if not EXPO.get('exp'):
        return data.tobytes(), 'no exposures'
    models, how = expo_models()
    shape = EXPO['shape']
    acc = np.zeros(shape, np.float32); cnt = np.zeros(shape, np.uint16)
    for mod, wd in models:
        fy, fx = _layer_to_det(wd, shape)
        inside = np.isfinite(mod)
        v = ndimage.map_coordinates(np.nan_to_num(mod), [fy, fx], order=1, cval=0, prefilter=False)
        c = ndimage.map_coordinates(inside.astype(np.float32), [fy, fx], order=1, cval=0, prefilter=False) > 0.99
        acc[c] += v[c]; cnt[c] += 1
        del fy, fx, v, c
    EXPO['exp'] = []
    fin = np.isfinite(data) & (data != 0)
    if not (cnt > 0).any():
        return data.tobytes(), 'no exposure covers the image'
    bg = np.where(cnt > 0, acc / np.maximum(cnt, 1), np.nan)
    if np.isnan(bg[fin]).any():  # pixels no model covers: nearest model value
        idx = ndimage.distance_transform_edt(np.isnan(bg), return_distances=False, return_indices=True)
        bg = bg[idx[0], idx[1]]
    bg -= np.nanpercentile(bg[fin], 5)  # shapes and offsets come out, the overall level stays
    data[fin] -= bg[fin]
    return data.tobytes(), how


def expo_clear():
    EXPO.clear()
    gc.collect()


def expo_local(name, data, header_text, factor):
    """Same as the browser (color_lab_worker.js expoBackground), with urllib: returns data minus the background."""
    t = time.time()
    expo_start(name, data, data.shape[0], data.shape[1], header_text, factor)
    url = s3url(name)
    off = 0
    for ext in range(12):
        text, hdr, start, size = _read_header(url, off)
        if hdr.get('EXTNAME', '').strip() == 'HDRTAB':
            break
        off = start + int(np.ceil(size / 2880)) * 2880
    else:
        step(f'{short(name)}: background per exposure: no list of exposures (HDRTAB)')
        return data
    members = uncal_members(text, _get(url, start, start + size - 1))
    for base, _ in members:
        cu = uncal_url(base, 'cal')
        _, _, s0, z0 = _read_header(cu, 0)
        ctext, _, cs, cz = _read_header(cu, s0 + int(np.ceil(z0 / 2880)) * 2880)
        expo_add(base, ctext, _get(cu, cs, cs + cz - 1))
    buf, how = expo_finish(data, data.shape[0], data.shape[1])
    expo_clear()
    step(f'{short(name)}: subtracted the MIRI background per exposure ({how}), {time.time() - t:.1f}s')
    return np.frombuffer(buf, np.float32).reshape(data.shape).copy()


# ---------- saturated MIRI cores from the raw ramps (uncal) ----------
# The pipeline leaves NaN where a pixel saturates early in the ramp, but the first frame of each integration is often
# still unsaturated there (Apep F770W-F2550W). Only frames 1-2 of each integration are read (HTTP range requests,
# only the detector rows that see the holes), so memory stays small whatever the size of the uncal files.
#   bias = 2 f1 - f2 (MIRI frames are equally spaced; the dithers move the source, so other exposures give the bias
#   under it), rate1 = (f1 - bias) / TFRAME, sampled onto the layer grid with each exposure's WCS (cal SCI header, SIP),
#   median over exposures, scaled to the layer in a ring around the holes and pasted into the holes.
UNCAL_SAT = 55000.   # raw DN: f1, f2 below this for the bias estimate
UNCAL_SAT1 = 61800.  # raw DN: f1 below this for the fill (the ramp tops out at ~62000; above ~55000 it is nonlinear, fine for a picture)
UNCAL_MAX_INTS = 4   # integrations read per exposure
UNCAL_MAX_EXP = 40   # exposures read per layer
UNCAL = {}           # state of the layer being filled


def is_miri(name):
    return '_miri_' in os.path.basename(name).lower()


def uncal_start(name, buf, ny, nx, header_text, factor):
    """Find the enclosed NaN holes of a MIRI layer (binned data, before fill). Returns the number of hole pixels
    (0 = nothing to do). Keeps the sky positions of a box around the holes for uncal_rows."""
    UNCAL.clear()
    if hasattr(buf, 'to_py'):
        buf = buf.to_py()
    data = np.frombuffer(buf, dtype=np.float32).reshape(int(ny), int(nx)) if not isinstance(buf, np.ndarray) else buf
    fin = np.isfinite(data) & (data != 0)
    holes = ndimage.binary_fill_holes(fin) & ~fin
    lab, n = label(holes)
    if not n:
        return 0
    # saturated cores: holes of >= 4 pixels with a bright rim (not mosaic-edge gaps or bad pixels in faint sky)
    size = ndimage.sum(holes, lab, np.arange(1, n + 1))
    rim = ndimage.binary_dilation(holes, iterations=2) & fin
    bright = np.nanpercentile(data[fin], 95)
    rim_level = ndimage.median(np.where(rim, data, np.nan), ndimage.grey_dilation(lab, size=5) * rim, np.arange(1, n + 1))
    keep = 1 + np.nonzero((size >= 4) & (np.asarray(rim_level) > bright))[0]
    if not len(keep):
        return 0
    holes = np.isin(lab, keep)
    sl = ndimage.find_objects(lab)
    ext = max(max(sl[i - 1][0].stop - sl[i - 1][0].start, sl[i - 1][1].stop - sl[i - 1][1].start) for i in keep)
    ys, xs = np.nonzero(holes)
    pad = int(max(6, 0.5 * ext))
    y0, y1 = max(ys.min() - pad, 0), min(ys.max() + pad + 1, int(ny))
    x0, x1 = max(xs.min() - pad, 0), min(xs.max() + pad + 1, int(nx))
    wcs = binned_wcs(header_text, int(factor))
    gy, gx = np.mgrid[y0:y1, x0:x1]
    ra, dec = wcs.wcs_pix2world(gx.ravel(), gy.ravel(), 0)
    UNCAL.update(name=name, box=(y0, y1, x0, x1), holes=holes[y0:y1, x0:x1], ra=ra, dec=dec, exp={}, rows=None)
    return int(holes.sum())


def uncal_members(header_text, buf):
    """Exposures of an i2d from its HDRTAB extension: list of [base name, TFRAME], e.g.
    ['jw05842001001_05101_00001_mirimage', 2.775]."""
    if hasattr(buf, 'to_py'):
        buf = buf.to_py()
    text = header_text + ' ' * (-len(header_text) % 2880)
    raw = bytes(buf)
    tab = fits.BinTableHDU.fromstring(text.encode('ascii') + raw + b'\0' * (-len(raw) % 2880)).data
    out, seen = [], set()
    for i in range(len(tab)):
        base = '_'.join(str(tab['FILENAME'][i]).split('_')[:4])
        if base in seen or not base.startswith('jw'):
            continue
        seen.add(base)
        out.append([base, float(tab['TFRAME'][i])])
    return out[:UNCAL_MAX_EXP]


def uncal_url(base, kind):
    return f'{S3}{base[:7]}/{base[:13]}/{base}_{kind}.fits'


def uncal_rows(base, cal_sci_header_text, tframe):
    """Detector rows [y0, y1) of exposure base that see the box around the holes, or None."""
    hdr = fits.Header.fromstring(cal_sci_header_text)
    w = WCS(hdr)
    try:
        x, y = w.all_world2pix(UNCAL['ra'], UNCAL['dec'], 0, quiet=True)
    except Exception:
        x, y = w.wcs_world2pix(UNCAL['ra'], UNCAL['dec'], 0)
    nx, ny = int(hdr['NAXIS1']), int(hdr['NAXIS2'])
    inside = (x > -1) & (x < nx) & (y > -1) & (y < ny)
    if not inside.any():
        return None
    UNCAL['exp'][base] = dict(x=x.astype(np.float32), y=y.astype(np.float32), tframe=float(tframe), nx=nx, ny=ny, s1=None, n1=None)
    return [int(max(np.floor(y[inside].min()) - 2, 0)), int(min(np.ceil(y[inside].max()) + 3, ny))]


def uncal_has(base):
    return base in UNCAL.get('exp', {})


def uncal_clear():
    UNCAL.clear()
    gc.collect()


def uncal_set_rows(y0, y1, nx):
    UNCAL['rows'] = (int(y0), int(y1))
    UNCAL['bsum'] = np.zeros((int(y1) - int(y0), int(nx)), np.float32)
    UNCAL['bcnt'] = np.zeros((int(y1) - int(y0), int(nx)), np.uint16)


def _u16(buf, shape):
    if hasattr(buf, 'to_py'):
        buf = buf.to_py()
    return (np.frombuffer(bytes(buf), '>u2') ^ 0x8000).reshape(shape).astype(np.float32)  # int16 with BZERO 32768


def uncal_add(base, f1buf, f2buf):
    """Frames 1 and 2 (raw bytes of rows UNCAL['rows']) of one integration of exposure base."""
    y0, y1 = UNCAL['rows']
    e = UNCAL['exp'][base]
    f1, f2 = _u16(f1buf, (y1 - y0, e['nx'])), _u16(f2buf, (y1 - y0, e['nx']))
    ok = (f1 < UNCAL_SAT) & (f2 < UNCAL_SAT)
    UNCAL['bsum'][ok] += (2 * f1 - f2)[ok]
    UNCAL['bcnt'][ok] += 1
    ok1 = f1 < UNCAL_SAT1
    if e['s1'] is None:
        e['s1'] = np.zeros(f1.shape, np.float32); e['n1'] = np.zeros(f1.shape, np.uint16)
    e['s1'][ok1] += f1[ok1]
    e['n1'][ok1] += 1


def uncal_fill(buf, ny, nx):
    """Paste the frame-1 image into the holes of the layer (binned data, as given to uncal_start).
    Returns (filled data bytes, holes before, holes after, ring scale)."""
    if hasattr(buf, 'to_py'):
        buf = buf.to_py()
    data = np.frombuffer(buf, dtype=np.float32).reshape(int(ny), int(nx)).copy() if not isinstance(buf, np.ndarray) else buf.copy()
    y0r, y1r = UNCAL['rows']
    with np.errstate(all='ignore'):
        bias = UNCAL['bsum'] / UNCAL['bcnt']
    bias[UNCAL['bcnt'] == 0] = np.nan
    col = np.nanmedian(bias, axis=0)  # pixels saturated in every exposure: median of the column
    col[np.isnan(col)] = np.nanmedian(bias)
    bias = np.where(np.isnan(bias), col[None, :], bias)
    y0, y1, x0, x1 = UNCAL['box']
    shape = (y1 - y0, x1 - x0)
    samples = []
    for base, e in UNCAL['exp'].items():
        if e['s1'] is None:
            continue
        with np.errstate(all='ignore'):
            r1 = (e['s1'] / e['n1'] - bias) / e['tframe']
        r1[e['n1'] == 0] = np.nan
        if e['nx'] == 1032:  # full frame: coronagraph / LRS area left of column 361, reference columns at the right
            r1[:, :361] = np.nan
            r1[:, 1028:] = np.nan
        s = map_coordinates(r1, [e['y'] - y0r, e['x']], order=1, cval=np.nan, prefilter=False)
        samples.append(s.reshape(shape).astype(np.float32))
        e['s1'] = e['n1'] = None
    UNCAL['bsum'] = UNCAL['bcnt'] = None
    holes = UNCAL['holes']
    if not samples:
        return data.tobytes(), int(holes.sum()), int(holes.sum()), float('nan')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        comb = np.nanmedian(np.array(samples), axis=0)
    del samples
    box = data[y0:y1, x0:x1]
    ring = ndimage.binary_dilation(holes, iterations=3) & ~holes & np.isfinite(box) & (box != 0) & np.isfinite(comb) & (comb > 0)
    if ring.sum() < 5:
        return data.tobytes(), int(holes.sum()), int(holes.sum()), float('nan')
    k = float(np.median(box[ring] / comb[ring]))
    put = holes & np.isfinite(comb)
    box[put] = k * comb[put]
    return data.tobytes(), int(holes.sum()), int((holes & ~put).sum()), k


def uncal_local(name, data, header_text, factor):
    """Same as the browser (color_lab_worker.js uncalFill), with urllib: returns data with the holes filled."""
    t = time.time()
    n = uncal_start(name, data, data.shape[0], data.shape[1], header_text, factor)
    if not n:
        step(f'{short(name)}: raw frames: no saturated holes')
        return data
    url = s3url(name)
    off = 0
    for ext in range(12):
        text, hdr, start, size = _read_header(url, off)
        if hdr.get('EXTNAME', '').strip() == 'HDRTAB':
            break
        off = start + int(np.ceil(size / 2880)) * 2880
    else:
        step(f'{short(name)}: raw frames: no list of exposures (HDRTAB)')
        return data
    members = uncal_members(text, _get(url, start, start + size - 1))
    rows = []
    for base, tframe in members:
        cu = uncal_url(base, 'cal')
        _, _, s0, z0 = _read_header(cu, 0)
        ctext, _, _, _ = _read_header(cu, s0 + int(np.ceil(z0 / 2880)) * 2880)
        r = uncal_rows(base, ctext, tframe)
        if r:
            rows.append(r)
    if not rows:
        step(f'{short(name)}: raw frames: no exposure covers the holes')
        return data
    y0, y1 = min(r[0] for r in rows), max(r[1] for r in rows)
    nxd = next(iter(UNCAL['exp'].values()))['nx']
    uncal_set_rows(y0, y1, nxd)
    nbytes = 0
    for base in list(UNCAL['exp']):
        uu = uncal_url(base, 'uncal')
        _, _, s0, z0 = _read_header(uu, 0)
        _, h1, d1, _ = _read_header(uu, s0 + int(np.ceil(z0 / 2880)) * 2880)
        fx, fy, ng, ni = h1['NAXIS1'], h1['NAXIS2'], h1['NAXIS3'], h1['NAXIS4']
        for i in range(min(ni, UNCAL_MAX_INTS)):
            a = d1 + (i * ng) * fy * fx * 2
            f1 = _get(uu, a + y0 * fx * 2, a + y1 * fx * 2 - 1)
            f2 = _get(uu, a + (fy + y0) * fx * 2, a + (fy + y1) * fx * 2 - 1)
            uncal_add(base, f1, f2)
            nbytes += len(f1) + len(f2)
    out, before, after, k = uncal_fill(data, data.shape[0], data.shape[1])
    step(f'{short(name)}: raw frames: {len(UNCAL["exp"])} exposures, rows {y0}-{y1}, {nbytes / 2 ** 20:.0f} MB; '
         f'saturated hole pixels {before} -> {after}, scale {k:.3g}, {time.time() - t:.1f}s')
    UNCAL.clear()
    return np.frombuffer(out, np.float32).reshape(data.shape).copy()


def _add(name, data, header_text, factor, fill, mask=None, bg=True):
    """mask: fraction of cosmic-ray pixels per pixel of data (read_sci), kept as layer 'cosmic' (see reproject_to).
    bg: MIRI background of long-wavelength filters (MIRI_BG_ARCSEC), see bg_mode: auto, smooth, rowcol or off."""
    hdr = fits.Header.fromstring(header_text)
    WCSNAME[name] = str(hdr.get('WCSNAME', '') or '').strip()
    if mask is not None:
        CRMASK[name] = mask
    else:
        CRMASK.pop(name, None)
    if fill:
        t = time.time()
        hst = lambda d: fill_gaps(d, thin=max(2, int(np.ceil(GAP_THIN / factor))))  # noqa: E731
        data, n, it = (fill_holes if os.path.basename(name).lower().startswith('jw') or is_roman(name) else fill_euclid_nisp if is_nisp(name) else fill_euclid if is_cutout(name) else hst)(data)
        step(f'{short(name)}: fill holes, {n} hole pixels, {it} iterations, {time.time() - t:.1f}s')
    wcs = binned_wcs(header_text, factor)
    mode = bg_mode(bg)
    arcsec = miri_bg_arcsec(name) if mode not in ('off', 'expo') else None
    if mode == 'rowcol' and not arcsec and re.search(r'_miri_(?:[a-z0-9]+-)?f\d+[wcm]', os.path.basename(name).lower()):
        arcsec = 30  # rows x columns also for F560W / F770W, whose single pointings show the same edge glow
    if arcsec:
        t = time.time()
        block = int(round(arcsec / (float(np.mean(proj_plane_pixel_scales(wcs))) * 3600)))
        sky = np.where(data == 0, np.nan, data)  # zeros outside the footprint are not sky
        if mode == 'rowcol':
            bgr, how = rowcol_background(sky, factor)
        else:
            bgr, how = miri_background(sky, block, float(np.mean(proj_plane_pixel_scales(wcs))) * 3600, factor)
        data = np.where(np.isnan(sky), data, data - bgr)
        del sky, bgr
        step(f'{short(name)}: subtracted the MIRI background ({how}), {time.time() - t:.1f}s')
    RAW[name] = (data, wcs, factor, (int(hdr['NAXIS1']), int(hdr['NAXIS2'])))


def has_layer(name):
    return name in RAW


def grid(ref):
    """(shape, WCS) of the reference grid: the reference layer's own, or extended to cover mosaic tiles."""
    return GRID[ref][:2] if ref in GRID else (RAW[ref][0].shape, RAW[ref][1])


def gridscale(ref):
    """Pixel size (arcsec) of the reference grid."""
    return float(np.mean(proj_plane_pixel_scales(grid(ref)[1])) * 3600)


def set_grid(ref, names, align='sky', mosaic=True, max_factor=4):
    """Mosaics of tiles that do not overlap (e.g. a galaxy in two halves from different visits): with mosaic on and
    sky alignment, the reference grid is extended to cover all images of filters that have two or more images, so a
    tile outside the reference image is not cut away. Same orientation and pixel size as the reference; when the
    extended grid would exceed max_factor x the reference's pixels, it is coarsened by an integer factor.
    A single image of another filter never extends the grid (the reference still crops it)."""
    old = GRID.get(ref)
    new = None
    if align == 'sky' and mosaic and ref in RAW:
        groups = {}
        for n in names:
            groups.setdefault((short(n).lower(), round(wavelength(n))), []).append(n)
        tiles = [n for g in groups.values() if len(g) > 1 for n in g if n in RAW]
        if tiles:
            (ny, nx), rw = RAW[ref][0].shape, RAW[ref][1]
            xs, ys = [-0.5, nx - 0.5], [-0.5, ny - 0.5]
            for n in tiles:
                data, w = RAW[n][:2]
                fin = np.isfinite(data)
                rows, cols = np.nonzero(fin.any(1))[0], np.nonzero(fin.any(0))[0]
                if not len(rows):
                    continue
                cx = np.array([cols[0], cols[-1], cols[0], cols[-1]], float) + np.array([-0.5, 0.5, -0.5, 0.5])
                cy = np.array([rows[0], rows[0], rows[-1], rows[-1]], float) + np.array([-0.5, -0.5, 0.5, 0.5])
                x, y = rw.world_to_pixel_values(*w.pixel_to_world_values(cx, cy))
                xs += list(x)
                ys += list(y)
            x0, x1 = int(np.floor(min(xs) + 0.5)), int(np.ceil(max(xs) - 0.5))
            y0, y1 = int(np.floor(min(ys) + 0.5)), int(np.ceil(max(ys) - 0.5))
            if x0 < -1 or y0 < -1 or x1 > nx or y1 > ny:  # tiles reach beyond the reference image
                x0, y0, x1, y1 = min(x0, 0), min(y0, 0), max(x1, nx - 1), max(y1, ny - 1)
                W, H = x1 - x0 + 1, y1 - y0 + 1
                k = max(1, int(np.ceil(np.sqrt(W * H / (max_factor * nx * ny)))))
                w = rw.deepcopy()
                # 0-based: old p = x0 + q * k + (k - 1) / 2 for new pixel q
                w.wcs.crpix = [(w.wcs.crpix[0] - 1 - x0 - (k - 1) / 2) / k + 1, (w.wcs.crpix[1] - 1 - y0 - (k - 1) / 2) / k + 1]
                if k > 1:
                    if w.wcs.has_cd():
                        w.wcs.cd = w.wcs.cd * k
                    else:
                        w.wcs.cdelt = w.wcs.cdelt * k
                w.wcs.set()
                shape = (-(-H // k), -(-W // k))
                new = (shape, w, (shape, tuple(np.round(w.wcs.crpix, 6)), k), list(names))
    sig = lambda g: g[2] if g else None
    if sig(old) != sig(new):
        for k_ in [k_ for k_ in REPROJ if k_[1] == ref]:
            del REPROJ[k_]
        for k_ in [k_ for k_ in BAKED if k_[1] == ref]:
            del BAKED[k_]
    if new is None:
        GRID.pop(ref, None)
    else:
        GRID[ref] = new
        if sig(old) != sig(new):
            (gy, gx), k = new[0], new[2][2]
            step(f'mosaic: reference grid extended to cover all tiles, {gx}x{gy} ({gx * gy / 1e6:.1f} MP)' +
                 (f', {k}x coarser than {short(ref)} to stay within {max_factor}x its size' if k > 1 else ''))
    return new


def reproject_to(name, ref, align='sky', shift=(0, 0), chunk=256, what='data', cache=True):
    """Layer `name` on the grid of `ref`, moved by shift = (dx, dy) ref pixels (right, up), so a nudge brings in the
    layer's own data instead of empty edges. align 'sky': by WCS; 'pixels': centers matched and the pixel scale of ref,
    ignoring the sky position (moving targets, where the stars move between images).
    what 'cosmic': the layer's cosmic-ray mask (fraction of removed pixels, CRMASK) instead of its data, processed
    the same way (not cached; None when the layer was not cleaned). cache False: not kept (one-off grids)."""
    shift = (int(shift[0]), int(shift[1]))
    key = (name, ref, align, shift, GRID[ref][2] if ref in GRID else None)
    cosmic = what == 'cosmic'
    if cosmic and name not in CRMASK:
        return None
    if not cosmic and key in REPROJ:
        step(f'{short(name)}: reprojected layer cached')
        return REPROJ[key]
    data, wcs = (CRMASK[name] if cosmic else RAW[name][0]), RAW[name][1]
    own = name == ref and ref not in GRID  # the reference on its own grid
    if own and shift == (0, 0):
        out = data
    else:
        t = time.time()
        (ny, nx), ref_wcs = grid(ref)
        ly, lx = data.shape
        s = pixscale(ref) / pixscale(name)  # layer pixels per ref pixel
        out = np.empty((ny, nx), np.float32)
        xx = np.arange(nx, dtype=np.float64) - shift[0]
        for y0 in range(0, ny, chunk):
            y1 = min(ny, y0 + chunk)
            gx, gy = np.meshgrid(xx, np.arange(y0, y1, dtype=np.float64) - shift[1])
            if align == 'pixels' or own:
                px, py = (gx - (nx - 1) / 2) * s + (lx - 1) / 2, (gy - (ny - 1) / 2) * s + (ly - 1) / 2
            else:
                lon, lat = ref_wcs.pixel_to_world_values(gx, gy)
                px, py = wcs.world_to_pixel_values(lon, lat)
            out[y0:y1] = map_coordinates(data, [py, px], order=1, cval=np.nan, prefilter=False)
        how = 'pixel grid' if align == 'pixels' else 'grid'
        step(f'{short(name)}: {"cosmic-ray mask " if cosmic else ""}reprojected onto {short(ref)} {how} ({nx}x{ny})' + (f', moved {shift[0]:+d}, {shift[1]:+d} px' if any(shift) else '') + f', {time.time() - t:.1f}s')
    if cosmic or not cache:
        return out
    for k in [k for k in REPROJ if k[:3] == key[:3] and k != key]:  # keep one version per layer (shift, grid)
        del REPROJ[k]
    REPROJ[key] = out
    return out


def gaia_aligned(name):
    """HST: WCSNAME says so (e.g. IDC_...-FIT_REL_GAIAeDR3); JWST pipeline products and Euclid are tied to Gaia."""
    return os.path.basename(name).startswith('jw') or is_euclid(name) or is_roman(name) or 'GAIA' in WCSNAME.get(name, '').upper()


def _point_sources(img, edge=4):
    """High-pass image in noise units, clipped to 0..50: stars and compact knots stand out, smooth light and sky
    are ~0. Pixels near the footprint edge are 0 so the edge itself does not pull the alignment to no shift."""
    good = np.isfinite(img)  # not "!= 0": photon-counting UV images (ACS/SBC) have real zeros
    if good.sum() < 100:
        return None
    x = np.where(good, img, np.median(img[good])).astype(np.float32)
    r = x - ndimage.median_filter(x, 5)
    s = 1.4826 * np.median(np.abs(r[good])) + 1e-12
    r = np.clip(r / s, 0, 50)
    r[~ndimage.binary_erosion(good, iterations=edge)] = 0
    return r


def _xcorr(a, b, maxs):
    """(dx, dy, snr, at_limit): moving b by (dx, dy) pixels (right, up) best matches a; snr = peak height over the scatter
    of the correlation within +-maxs."""
    ny, nx = a.shape
    shape = (ny + maxs, nx + maxs)  # zero padding: no wrap-around
    c = np.fft.irfft2(np.fft.rfft2(a, shape) * np.conj(np.fft.rfft2(b, shape)), shape)
    w = np.roll(np.roll(c, maxs, 0), maxs, 1)[:2 * maxs + 1, :2 * maxs + 1]
    iy, ix = np.unravel_index(np.argmax(w), w.shape)
    med = np.median(w)
    snr = (w[iy, ix] - med) / (1.4826 * np.median(np.abs(w - med)) + 1e-12)
    edge = ix in (0, 2 * maxs) or iy in (0, 2 * maxs)
    fx = fy = 0.0
    if not edge:  # sub-pixel peak: parabola through the peak and its neighbours
        l, m, r = w[iy, ix - 1], w[iy, ix], w[iy, ix + 1]
        fx = float(np.clip(0.5 * (l - r) / (l - 2 * m + r - 1e-12), -0.5, 0.5))
        l, r = w[iy - 1, ix], w[iy + 1, ix]
        fy = float(np.clip(0.5 * (l - r) / (l - 2 * m + r - 1e-12), -0.5, 0.5))
    return ix - maxs + fx, iy - maxs + fy, float(snr), edge


def auto_align(names, ref=None, align='sky', max_arcsec=3.0, min_snr=6.0):  # false matches score 3-4.5
    """Nudges (arcsec, right / up, as compose_rgb's shifts) that line up the stars and compact knots of all layers,
    found by cross-correlation. Layers whose WCS is aligned to Gaia stay put (they agree with each other) and each
    other layer is matched to the one of them that it resembles most (clearest match; a far-UV image may match the
    infrared better than the optical). Without Gaia-aligned layers, the reference stays put.
    Each layer is compared on the finer of its own grid and the reference grid: a small, sharp image (e.g. ACS/SBC)
    keeps its knots, which a coarse reference grid would blur away; the shift is then turned into the reference frame.
    Returns {name: [dx, dy]} for all names (anchors [0, 0]); a layer whose match is not clear keeps [0, 0] and is
    reported in the log."""
    names = list(names.to_py() if hasattr(names, 'to_py') else names)
    names = [n for n in dict.fromkeys(names) if n in RAW]
    if not names:
        return {}
    ref = ref if ref in names else names[0]
    if align not in ('sky', 'pixels'):
        align = 'pixels' if any(MOVING.get(n) for n in names) else 'sky'
    t = time.time()
    anchors = [n for n in names if gaia_aligned(n)] or [ref]
    scale = gridscale(ref)
    step(f'auto-align: staying put: {", ".join(short(n) for n in anchors)}' +
         (' (WCS aligned to Gaia)' if gaia_aligned(anchors[0]) else ' (reference; no layer is aligned to Gaia)') +
         f', search +-{max_arcsec:.1f}"')
    out = {n: [0.0, 0.0] for n in names}
    on_ref = {}  # anchor -> point sources on the reference grid
    for n in names:
        if n in anchors:
            continue
        own = align == 'sky' and pixscale(n) < 0.8 * scale  # compare on the layer's own, finer grid
        grid = n if own else ref
        gs = pixscale(grid)
        maxs = max(3, int(np.ceil(max_arcsec / gs)))
        b = _point_sources(RAW[n][0] if own else reproject_to(n, ref, align))
        best = None
        for anc in anchors:
            if own:
                a = _point_sources(reproject_to(anc, n, align, cache=False))
            else:
                if anc not in on_ref:
                    on_ref[anc] = _point_sources(reproject_to(anc, ref, align))
                a = on_ref[anc]
            if a is None or b is None:
                continue
            r = _xcorr(a, b, maxs)
            if best is None or (not r[3] and (best[1][3] or r[2] > best[1][2])):
                best = (anc, r)
        wcs = WCSNAME.get(n, '') or 'no WCSNAME'
        where = f'on its own grid ({gs:.3f}"/px)' if own else 'on the reference grid'
        if best is None:
            step(f'auto-align: {short(n)}: no overlap with {", ".join(short(a) for a in anchors)}, left as is')
            continue
        anc, (dx, dy, snr, edge) = best
        if snr < min_snr or edge:
            step(f'auto-align: {short(n)}: no clear match {where} (best confidence {snr:.0f}, with {short(anc)}'
                 f'{", at the search limit" if edge else ""}), left as is [{wcs}]')
            continue
        if own:  # the shift on the layer's grid -> on the sky -> on the reference grid
            w, rw = RAW[n][1], grid(ref)[1]
            ny, nx = RAW[n][0].shape
            cx, cy = (nx - 1) / 2, (ny - 1) / 2
            lon, lat = w.pixel_to_world_values(np.array([cx, cx + dx]), np.array([cy, cy + dy]))
            rx, ry = rw.world_to_pixel_values(lon, lat)
            sx, sy = float(rx[1] - rx[0]) * scale, float(ry[1] - ry[0]) * scale
        else:
            sx, sy = dx * scale, dy * scale
        out[n] = [sx, sy]
        step(f'auto-align: {short(n)}: {sx:+.2f}", {sy:+.2f}" ({sx / scale:+.1f}, {sy / scale:+.1f} px of the reference), '
             f'confidence {snr:.0f} with {short(anc)} {where} [{wcs}]')
    step(f'auto-align: {time.time() - t:.1f}s')
    return out

def clear():
    RAW.clear()
    GRID.clear()
    CRMASK.clear()
    REPROJ.clear()
    BAKED.clear()
    gc.collect()


def drop_layer(name):
    """Forget one layer and everything derived from it (a Euclid cutout whose area changed)."""
    RAW.pop(name, None)
    CRMASK.pop(name, None)
    for d in (REPROJ, BAKED):
        for k in [k for k in d if name in k[:2]]:
            del d[k]
    for r in [r for r in GRID if r == name or name in GRID[r][3]]:
        del GRID[r]


def forget(keep, max_raw=8):
    """Free memory before a compose. `keep` = names about to be used (keep[0] is the reference).
    Raw layers are kept LRU up to max_raw so toggling a checkbox does not re-download;
    reprojected layers are kept only for the current reference."""
    keep = list(keep)
    for name in keep:  # mark as recently used
        if name in RAW:
            RAW[name] = RAW.pop(name)
    extra = [k for k in RAW if k not in keep]
    for k in extra[:max(0, len(RAW) - max(max_raw, len(keep)))]:
        del RAW[k]
        CRMASK.pop(k, None)
    ref = keep[0] if keep else None
    for k in [k for k in REPROJ if k[1] != ref or k[0] not in RAW]:
        del REPROJ[k]
    for r in [r for r in GRID if r != ref or r not in RAW]:
        del GRID[r]
    gc.collect()


DEFAULTS = dict(method='rgb', func='none', factor=2.0, lims=[0.03, 0.98], grey=True, shifts=None, ref=None, area=None,
                subtract_blue=0.5, align='auto', fill_edges=False, mosaic=True, levels=True, tame=None,
                layer_lims=None, euclid=None, gains=None, balance=False, ref_bg=False)
REF_GREY = {}  # 'img': uint8 (ny, nx) grey of the reference of the last compose when it is in no channel; 'cover': bool, color data there


def ref_background(rgb8, grey8):
    """The reference in grey behind the colors. grey8 is 0 where a color layer has data (compose_rgb), so it shows
    only outside the colors' footprint; elsewhere as far as the colors are dark (alpha = their brightest channel).
    uint8 in, uint8 out; same as the page's view."""
    a = rgb8.max(-1, keepdims=True).astype(np.float32) / 255
    return np.clip(np.round(rgb8 + (1 - a) * grey8[..., None].astype(np.float32)), 0, 255).astype(np.uint8)
LAST_GAINS = [1.0, 1.0, 1.0]  # color gains of the last compose (the page reads them after Balance)


def balance_gains(rgb):
    """Gains that give the three channels the same presence: their means, weighted by brightness (so the objects
    count, not the dark sky), become equal. The weakest channel keeps 1."""
    x = np.nan_to_num(np.asarray(rgb, np.float64), nan=0.0)
    lum = x.mean(-1)
    w = lum.sum()
    if w <= 0:
        return [1.0, 1.0, 1.0]
    means = (x * lum[..., None]).reshape(-1, 3).sum(0) / w
    if (means <= 0).any():
        return [1.0, 1.0, 1.0]
    return [float(v) for v in means.min() / means]


def apply_gains(rgb, o, rescale=True):
    """Color gains (o['gains'] [r, g, b], or balance_gains with o['balance']): each channel times its gain, then
    (rescale) scaled together so 99.9% of the brightest channel is white, so the gains set the color balance, not
    the brightness. Sets LAST_GAINS."""
    g = balance_gains(rgb) if o.get('balance') else [float(v) for v in (o.get('gains') or [1, 1, 1])]
    LAST_GAINS[:] = g
    if all(abs(v - 1) < 1e-6 for v in g):
        return rgb
    rgb = rgb * np.asarray(g, rgb.dtype)
    step(('balance: ' if o.get('balance') else '') + 'color gains ' + ', '.join(f'{c} {v * 100:.0f}%' for c, v in zip('RGB', g)))
    if rescale:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            top = np.nanquantile(np.nanmax(rgb, -1), 0.999)
        if top > 0:
            rgb = np.clip(rgb / top, 0, 1)
    return rgb


def area_mask(area, shape):
    """area = [x0, x1, y0, y1] as fractions of the reference image (FITS orientation, y up) -> bool mask."""
    ny, nx = shape
    x0, x1 = sorted(float(v) for v in area[:2])
    y0, y1 = sorted(float(v) for v in area[2:])
    ix0, ix1 = int(np.floor(x0 * nx)), max(int(np.ceil(x1 * nx)), int(np.floor(x0 * nx)) + 1)
    iy0, iy1 = int(np.floor(y0 * ny)), max(int(np.ceil(y1 * ny)), int(np.floor(y0 * ny)) + 1)
    m = np.zeros(shape, bool)
    m[max(iy0, 0):min(iy1, ny), max(ix0, 0):min(ix1, nx)] = True
    return m


# method 'euclid': the four Euclid bands blended as in Jackie Branc's Euclid pipeline (section 3.2, a Blender
# compositing graph): each stretched band raised to a gamma (Gamma node: out = in ** gamma), two bands added per
# channel, then saturation and a master gamma (Color Correction node). (band, channel 0-2, gamma)
EUCLID_BLEND = (('NISP-H', 0, 0.9), ('NISP-J', 0, 1.6), ('NISP-J', 1, 1.0), ('VIS', 1, 1.0), ('VIS', 2, 1.0), ('NISP-Y', 2, 0.9))
EUCLID_BLEND_SAT = 2.51    # saturation around the luminance (values of her sample .blend, NGC 1515; the PDF figure rounds)
EUCLID_BLEND_GAMMA = 1.01  # master gamma: out = in ** (1 / gamma)
EUCLID_BLEND_SHADOW_GAMMA = 0.94  # extra gamma of the shadows (mean level below 0.2, blended over 0.1-0.3, as in Blender)
EUCLID_BLEND_WB = 90       # white balance: the brightest (100 - this)% of pixels are grey on average (the pipeline's
                           # bands are balanced by hand in GIMP first; without it J ** 1.6 in R leaves everything cyan)


def euclid_band(name):
    """'VIS', 'NISP-Y', 'NISP-J', 'NISP-H' or None"""
    m = re.search(r'_(vis|nisp-[yjh])\b', os.path.basename(name), re.I) if is_euclid(name) else None
    return m[1].upper() if m else None


def euclid_blend(bands, shape):
    """bands {band: stretched layer 0-1, NaN = no data} -> RGB float (ny, nx, 3). Each channel is the mean of its two
    terms (the Add node, halved so it stays 0-1; where only one has data, that one); then the channels are scaled so
    the median of the brightest pixels (EUCLID_BLEND_WB) is grey, before saturation."""
    rgb = np.zeros(shape + (3,), np.float32)
    cnt = np.zeros(shape + (3,), np.float32)
    for band, ch, g in EUCLID_BLEND:
        if band not in bands:
            continue
        lay = bands[band]
        ok = np.isfinite(lay)
        rgb[..., ch][ok] += np.clip(lay[ok], 0, None) ** g
        cnt[..., ch] += ok
    with np.errstate(invalid='ignore', divide='ignore'):
        rgb = np.where(cnt > 0, rgb / np.maximum(cnt, 1), np.nan)
    v = rgb[::2, ::2].reshape(-1, 3)
    v = v[np.isfinite(v).all(1)]
    if len(v):
        m = v.mean(1)
        bal = np.median(v[m >= np.percentile(m, EUCLID_BLEND_WB)], 0)
        if (bal > 0).all():
            rgb *= (bal.mean() / bal).astype(np.float32)
    lum = np.nansum(rgb * np.array([0.2126, 0.7152, 0.0722], np.float32), -1, keepdims=True)
    shadow = np.clip(0.5 - (np.nanmean(rgb, -1, keepdims=True) - 0.2) / 0.2, 0, 1)  # Color Correction node: 1 below 0.1, 0 above 0.3
    gamma = EUCLID_BLEND_GAMMA * (1 + shadow * (EUCLID_BLEND_SHADOW_GAMMA - 1))
    rgb = lum + EUCLID_BLEND_SAT * (rgb - lum)
    return np.clip(rgb, 0, None) ** (1 / gamma)


def stretch(lay, name, func='none', factor=2.0, lims=(0.03, 0.98), sample=None):
    t = time.time()
    lims = [float(lims[0]), float(lims[1])]
    if not np.any(np.isfinite(lay) & (lay != 0)):
        step(f'{short(name)}: no data on the reference grid (it does not overlap the reference image)')
        return np.full(lay.shape, np.nan, np.float32)
    if func == 'log':
        lay = log1(lay)
    elif func == 'asinh':
        lay = asinh(lay)
    factor = None if factor in (None, 0, 'linear') else float(factor)
    if sample is not None:
        v = lay[sample]
        if np.count_nonzero(v[np.isfinite(v)]) < 10:
            step(f'{short(name)}: selected area is empty in this layer, using the whole image')
            sample = None
    out = level_adjust(lay, lims=lims, factor=factor, sample=sample)
    desc = (f'{func} -> ' if func in ('log', 'asinh') else '') + f'level_adjust(factor={"None (linear)" if factor is None else f"{factor:g}"}, lims={lims[0] * 100:g}%-{lims[1] * 100:g}%{" of selected area" if sample is not None else ""})'
    step(f'{short(name)}: {desc}, {time.time() - t:.1f}s')
    return out


def tame_layers(layers, is_target, mode):
    """Stretched layers (NaN = no data), is_target: flags of the layer(s) to tame. reduce: where a target layer is above
    every other layer it is lowered to the highest of them. whiten: there all layers get the target's value, so the
    pixel turns white (grey) instead of the target's color. Pixels with no other layer are left as they are."""
    others = [l for l, t in zip(layers, is_target) if not t]
    if not others:
        return layers
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        mx = np.nanmax(np.stack(others), 0)
    for i, t in enumerate(is_target):
        if not t:
            continue
        over = layers[i] > mx  # False where either is NaN
        if mode == 'reduce':
            layers[i][over] = mx[over]
        else:
            v = layers[i][over].copy()
            for l in layers:
                l[over] = v
    return layers


def tame_channels(rgb, ich, mode):
    """rgb (ny, nx, 3) 0-1: where channel ich is above both others, reduce: lower it to the higher of them;
    whiten: give all channels its value. Returns the fraction of pixels changed."""
    mx = np.max(rgb[..., [k for k in range(3) if k != ich]], -1)
    over = rgb[..., ich] > mx
    if mode == 'reduce':
        rgb[..., ich][over] = mx[over]
    else:
        rgb[over] = rgb[..., ich][over][:, None]
    return float(over.mean())


def match_levels(stack, min_px=300):
    """Constant sky level of each image of a mosaic, relative to the others: the sky differs between visits (zodiacal light
    changes with the date), often by more than the faint light in the images, so an image looks black or washed out and its
    edges show. From the median differences where images overlap (least squares over all pairs); images that overlap,
    directly or through others, get a common level, which is the mean of theirs. -> list to subtract, 0 for an image
    without overlaps. stack: (n, ny, nx), NaN = no data."""
    n = len(stack)
    x = stack[:, ::2, ::2]  # a quarter of the pixels is enough for a median
    pairs = []
    for i in range(n):
        for j in range(i + 1, n):
            d = x[i] - x[j]
            d = d[np.isfinite(d)]
            if d.size >= min_px / 4:
                pairs.append((i, j, float(np.median(d)), np.sqrt(d.size)))
    off = np.zeros(n)
    if not pairs:
        return off
    a, b, group = np.zeros((len(pairs), n)), np.zeros(len(pairs)), np.arange(n)
    for k, (i, j, d, w) in enumerate(pairs):
        a[k, i], a[k, j], b[k] = w, -w, w * d
        group[group == group[j]] = group[i]
    off = np.linalg.lstsq(a, b, rcond=None)[0]
    for g in set(group.tolist()):
        off[group == g] -= off[group == g].mean()
    return off


def compose_rgb(red, green, blue, **opts):
    """Returns uint8 (ny, nx, 3) with FITS orientation (origin lower-left). Reference = first layer listed.
    opts: method 'rgb' (layers per channel, like the bot) | 'euclid' (the Euclid bands blended, EUCLID_BLEND) | 'filt05' (all layers colored by wavelength, like auto_plot)
    | 'natural' (each layer in the color of its wavelength, opts colors {name: (r, g, b)} 0-1),
    func 'none' | 'log' | 'asinh', factor 1-4 | None (linear), lims [low, high] quantiles, grey (grey_zeros),
    shifts {name: [dx, dy]} in arcsec (right, up), so nudges keep their size on the sky at any resolution or reference,
    ref: name of the layer whose grid all others are reprojected to (like auto_plot's reproject_to); None = first listed;
    a loaded layer in no channel gives only its grid (e.g. to show Euclid on the grid of a JWST image),
    area: [x0, x1, y0, y1] fractions of the reference image (y up): limits and histogram are sampled there only,
    levels: with mosaic, even out the sky levels of the images of a filter where they overlap (match_levels),
    layer_lims: {filter: [low, high]} limits of single filters (e.g. {'f2550w': [0.1, 0.98]}), others use lims,
    tame: [mode, target], mode 'reduce' | 'whiten', target 'R' | 'G' | 'B' (channels of the result) or a filter
    (e.g. 'f2550w', its stretched layer before coloring): see tame_layers / tame_channels."""
    o = dict(DEFAULTS)
    o.update({k: v for k, v in opts.items() if v is not None or k == 'factor'})
    set_filters(o.get('filters'))
    EUCLID.update(o.get('euclid') or {})
    red, green, blue = list(red), list(green), list(blue)
    allnames = list(dict.fromkeys(red + green + blue))
    if not allnames:
        raise ValueError('no layers chosen')
    ref = o['ref'] if o['ref'] in allnames or o['ref'] in RAW else allnames[0]
    if o['method'] == 'euclid' and not o['ref']:  # Jackie blend: the VIS grid, its finer pixels
        ref = next((n for n in allnames if euclid_band(n) == 'VIS'), ref)
    align = o['align'] if o['align'] in ('sky', 'pixels') else ('pixels' if any(MOVING.get(n) for n in allnames) else 'sky')
    # a reference in no channel (e.g. a Euclid image to compare HST with) is a fixed frame: tiles never extend it,
    # so every image made on it has the same size and overlays it pixel by pixel
    set_grid(ref, allnames, align, o['mosaic'] and ref in allnames)
    ny, nx = grid(ref)[0]
    shifts = o['shifts'] or {}
    sample = area_mask(o['area'], (ny, nx)) if o['area'] else None
    if sample is not None:
        step(f'limits sampled from a {int(sample.any(1).sum())}x{int(sample.any(0).sum())} px area')
    scale = 1.0 / gridscale(ref)  # arcsec -> pixels of the reference grid
    hst = [n for n in allnames if WCSNAME.get(n) and not os.path.basename(n).startswith('jw') and not is_roman(n)]
    loose = [n for n in hst if not gaia_aligned(n)]
    if loose and len(hst) > 1 and align == 'sky':
        step('note: not aligned to Gaia, may be off by up to ~1": ' + ', '.join(f'{short(n)} ({WCSNAME[n]})' for n in loose) +
             '. Auto-align can line them up.')
    if o['align'] not in ('sky', 'pixels'):
        step(f'align: {align}' + (' (moving target: the stars move between images, so layers are matched by pixels)' if align == 'pixels' else ''))
    # nudges in reference pixels; the reference keeps the frame, so a nudge of the reference moves the others the opposite way
    px = {n: (int(round(float(shifts.get(n, (0, 0))[0]) * scale)), int(round(float(shifts.get(n, (0, 0))[1]) * scale))) for n in allnames + [ref]}
    eff = {n: (px[n][0] - px[ref][0], px[n][1] - px[ref][1]) for n in allnames}
    if any(px[ref]):
        step(f'{short(ref)} is the reference: its nudge moves the other layers {-px[ref][0]:+d}, {-px[ref][1]:+d} px instead')

    def placed(name):  # reprojected onto the reference grid and nudged, not stretched
        dx, dy = eff[name]
        bkey = (name, ref, align, (ny, nx))
        if o['fill_edges']:  # build the current nudge into the reprojection: the edges get the layer's own data
            BAKED[bkey] = (dx, dy)
        bx, by = BAKED.get(bkey, (0, 0))
        lay = reproject_to(name, ref, align, (bx, by)).copy()
        rx, ry = dx - bx, dy - by
        if rx or ry:  # fast: move the reprojected layer (uncovered edges stay empty until Fill edges)
            lay = shift_layer(lay, rx, ry)
            step(f'{short(name)}: nudged {rx:+d} px right, {ry:+d} px up')
        return lay

    own = {str(k).lower(): v for k, v in (o['layer_lims'] or {}).items()}

    def lims(name):
        return own.get(short(name).lower(), o['lims'])

    def layer(name):
        return stretch(placed(name), name, o['func'], o['factor'], lims(name), sample)

    def units(names):
        """Layers to stretch: with mosaic, images of the same filter are one layer (list of names), else one each."""
        if not o['mosaic']:
            return [[n] for n in names]
        groups = {}
        for n in names:
            groups.setdefault((short(n).lower(), round(wavelength(n))), []).append(n)
        return list(groups.values())

    def unit_layer(group):
        """One stretched layer per filter. Several images of a filter are a mosaic: on the reference grid, each pixel
        is the median of the images that have data there (0 and NaN are no data), so segments complete
        each other, and the stretch (level_adjust) sees the whole mosaic at once, not each segment on its own."""
        if len(group) == 1:
            return layer(group[0])
        t = time.time()
        stack = np.empty((len(group), ny, nx), np.float32)
        for i, n in enumerate(group):
            stack[i] = placed(n)
        stack[stack == 0] = np.nan  # 0 = no data (negative values are sky noise and stay)
        off = match_levels(stack) if o['levels'] else np.zeros(len(group))
        if np.any(off):
            for i, v in enumerate(off):
                stack[i] -= np.float32(v)
            step(f'{short(group[0])}: sky levels matched where the images overlap ({", ".join(f"{-v:+.3g}" for v in off)})')
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            lay = np.nanmedian(stack, 0).astype(np.float32)
        cover = [float(np.isfinite(stack[i]).mean() * 100) for i in range(len(group))]
        del stack
        step(f'{short(group[0])}: mosaic of {len(group)} images (median where they overlap; each covers '
             f'{", ".join(f"{c:.0f}%" for c in cover)}, together {np.isfinite(lay).mean() * 100:.0f}%), {time.time() - t:.1f}s')
        return stretch(lay, group[0], o['func'], o['factor'], lims(group[0]), sample)

    tmode, ttarget = (list(o['tame']) + [None, None])[:2] if o['tame'] else (None, None)
    tmode = tmode if tmode in ('reduce', 'whiten') else None
    ttarget = str(ttarget or '')
    tamed = {}
    if tmode and ttarget.upper() not in ('R', 'G', 'B'):  # a filter: stretch all layers first, then tame
        if o['method'] in ('natural', 'filt05', 'euclid'):
            needed = units(sorted(allnames, key=wavelength))
        else:
            needed = [g for names in (red, green, blue) for g in units(names)]
        keys = list(dict.fromkeys(tuple(g) for g in needed))
        if any(short(k[0]).lower() == ttarget.lower() for k in keys):
            tamed = dict(zip(keys, tame_layers([unit_layer(list(k)) for k in keys], [short(k[0]).lower() == ttarget.lower() for k in keys], tmode)))
            step(f'{tmode} {ttarget}: ' + ('where it is above every other layer it is lowered to the highest of them' if tmode == 'reduce'
                                           else 'where it is above every other layer all layers get its value (white)'))
        else:
            step(f'{tmode} {ttarget}: no such layer, left as is')

    def unit_layer_t(group):
        k = tuple(group)
        return tamed[k].copy() if k in tamed else unit_layer(group)

    if o['method'] == 'euclid':
        bands, other = {}, []
        for group in units(sorted(allnames, key=wavelength)):
            b = euclid_band(group[0])
            if b and b not in bands:
                bands[b] = unit_layer_t(group)
            else:
                other.extend(group)
        if other:
            step('euclid blend: not used (not a Euclid band, or a second image of one): ' + ', '.join(short(n) for n in other))
        if not bands:
            raise ValueError('Jackie blend needs the Euclid VIS / NISP layers')
        missing_b = [b for b in ('VIS', 'NISP-Y', 'NISP-J', 'NISP-H') if b not in bands]
        rgb = euclid_blend(bands, (ny, nx))
        step('Jackie blend (after Jackie Branc): R = H^0.9 + J^1.6, G = J + VIS, B = VIS + Y^0.9, each the mean of its two; '
             f'brightest {100 - EUCLID_BLEND_WB:g}% balanced to grey, saturation {EUCLID_BLEND_SAT:g}, gamma {EUCLID_BLEND_GAMMA:g} (shadows {EUCLID_BLEND_SHADOW_GAMMA:g})' + (f'; missing {", ".join(missing_b)}' if missing_b else ''))
    elif o['method'] == 'natural':  # each filter in its own color (the page's spectrum bar), added, hues kept
        cols = o.get('colors') or {}
        rgb = np.zeros((ny, nx, 3), np.float64)
        for group in units(sorted(allnames, key=wavelength)):
            name = group[0]
            col = cols.get(name, (1.0, 1.0, 1.0))
            lay = unit_layer_t(group)
            lay[np.isnan(lay)] = 0
            for ich in range(3):
                rgb[..., ich] += lay * col[ich]
            step(f'{short(name)}: natural color RGB({col[0]:.2f}, {col[1]:.2f}, {col[2]:.2f})')
        rgb = apply_gains(rgb, o, rescale=False)  # before the scaling, which then keeps the brightness
        top = np.quantile(rgb.max(-1), 0.999)
        rgb = np.clip(rgb / (top if top > 0 else 1), 0, 1)
        step('natural: added, then scaled together (99.9% of the brightest channel = white), so each filter keeps its hue')
    elif o['method'] == 'filt05':
        groups = units(sorted(allnames, key=wavelength))
        cols = colors_by_filt([wavelength(g[0]) for g in groups], float(o['subtract_blue']))
        step(f'filt05: Blue % = {float(o["subtract_blue"]) * 100:g}')
        rgb = np.zeros((ny, nx, 3), np.float64)
        for group, col in zip(groups, cols):
            name = group[0]
            lay = unit_layer_t(group)
            lay[np.isnan(lay)] = 0
            for ich in range(3):
                rgb[..., ich] += lay * col[ich]
            step(f'{short(name)}: color by wavelength (filt05) = RGB({col[0]:.2f}, {col[1]:.2f}, {col[2]:.2f})')
        rgb /= np.max(rgb)
        rgb = blc_image(rgb)
        step('filt05: normalize, then stretch each color channel between its lowest and highest value')
    else:
        rgb = np.zeros((ny, nx, 3), np.float32)
        for ich, names in enumerate([red, green, blue]):
            if not names:
                continue
            acc = np.zeros((ny, nx), np.float32)
            cnt = np.zeros((ny, nx), np.uint16)
            groups = units(names)
            for group in groups:  # nanmean: a pixel covered by any of the layers keeps data (a plain mean needs all of them)
                lay = unit_layer_t(group)
                ok = ~np.isnan(lay)
                acc[ok] += lay[ok]
                cnt += ok
                del lay, ok
            with np.errstate(invalid='ignore', divide='ignore'):
                rgb[..., ich] = np.where(cnt > 0, acc / np.maximum(cnt, 1), np.nan)
            del acc, cnt
            step(f'{"RGB"[ich]} = ' + (f'nanmean of {len(groups)} layers' if len(groups) > 1 else short(names[0])))
        if not green and red and blue:  # like the bot with 2 files
            rgb[..., 1] = (rgb[..., 0] + rgb[..., 2]) / 2
            step('G = (R + B) / 2')
    if o['method'] != 'natural':
        rgb = apply_gains(rgb, o)
    missing = np.isnan(rgb)  # outside a channel's footprint (rgb method); filt05 already set those to 0
    rgb[missing] = 0
    if o['grey'] and o['method'] in ('filt05', 'natural', 'euclid'):
        rgb = grey_zeros(rgb, replace=np.max)
        step('grey missing: fill zero pixels of each channel with the max of the other two')
    elif o['grey']:
        # color_lab change: like grey_zeros(replace=np.max), but only where a channel has no data. The bot's grey_zeros
        # also fills pixels that are 0 because of noise (e.g. sky-subtracted MIRI after log, which sets negatives to 0),
        # painting faint areas with the other channels' values (purple / magenta speckle with a NIRCam blue).
        for ich in range(3):
            others = np.max(rgb[..., [k for k in range(3) if k != ich]], -1)
            rgb[..., ich][missing[..., ich]] = others[missing[..., ich]]
        step(f'grey missing: fill pixels outside a channel\'s footprint with max of the other two '
             f'({", ".join(f"{c} {missing[..., i].mean() * 100:.0f}%" for i, c in enumerate("RGB"))})')
    if tmode and ttarget.upper() in ('R', 'G', 'B'):
        n = tame_channels(rgb, 'RGB'.index(ttarget.upper()), tmode)
        step(f'{tmode} {ttarget.upper()}: {n * 100:.1f}% of pixels, where it is above both other channels, ' +
             ('lowered to the higher of them' if tmode == 'reduce' else 'made white (all channels get its value)'))
    out = np.clip(rgb * 255, 0, 255).astype(np.uint8)
    del rgb
    REF_GREY.clear()
    if ref not in allnames:  # grid only: its grey (factor 1, the same limits and function) can be the background
        g = stretch(reproject_to(ref, ref, align).copy(), ref, o['func'], 1.0, lims(ref), sample)
        g = np.clip(np.nan_to_num(g, nan=0.0) * 255, 0, 255).astype(np.uint8)
        covered = np.zeros((ny, nx), bool)  # where any color layer has data, the colors are opaque: no grey there
        for n in allnames:
            bx, by = BAKED.get((n, ref, align, (ny, nx)), (0, 0))  # as placed(), without its log
            lay = shift_layer(reproject_to(n, ref, align, (bx, by)), eff[n][0] - bx, eff[n][1] - by)
            covered |= np.isfinite(lay) & (lay != 0)
            del lay
        REF_GREY['img'], REF_GREY['cover'] = g, covered  # limits from the whole reference; the page masks the view
        del g, covered
        if o['ref_bg']:
            out = ref_background(out, np.where(REF_GREY['cover'], 0, REF_GREY['img']).astype(np.uint8))
            step(f'{short(ref)} (reference, in no color) in grey behind the colors')

    gc.collect()
    step(f'RGB image {nx}x{ny} ready')
    return out


def pixscale(name):
    """Pixel size (arcsec) of a loaded, downsampled layer."""
    return float(np.mean(proj_plane_pixel_scales(RAW[name][1])) * 3600)


def ref_info(name):
    """(block factor, CRVAL1, CRVAL2, pixel scale arcsec) of a loaded layer as the reference grid."""
    _, wcs, f, _ = RAW[name]
    return f, float(wcs.wcs.crval[0]), float(wcs.wcs.crval[1]), gridscale(name)


def footprint(name):
    """[RA, Dec, radius] in degrees: a circle around the center of the reference grid of a loaded layer that covers
    its corners (for SIMBAD)."""
    (ny, nx), w = grid(name)
    ra, dec = (float(v) for v in w.pixel_to_world_values((nx - 1) / 2, (ny - 1) / 2))
    cra, cdec = w.pixel_to_world_values(np.array([-0.5, nx - 0.5, -0.5, nx - 0.5]), np.array([-0.5, -0.5, ny - 0.5, ny - 0.5]))
    r0, d0, r1, d1 = np.radians(ra), np.radians(dec), np.radians(cra), np.radians(cdec)
    sep = np.degrees(np.arccos(np.clip(np.sin(d0) * np.sin(d1) + np.cos(d0) * np.cos(d1) * np.cos(r1 - r0), -1, 1)))
    return [ra, dec, float(np.max(sep))]


def sky_to_pix(name, ra, dec):
    """Pixel x, y (0-based, FITS orientation) on the reference grid of a loaded layer; NaN outside the image or its
    data (with an extended mosaic grid: outside the data of all its images)."""
    if hasattr(ra, 'to_py'):
        ra, dec = ra.to_py(), dec.to_py()
    ra, dec = np.atleast_1d(np.asarray(ra, float)), np.atleast_1d(np.asarray(dec, float))
    (ny, nx), w = grid(name)
    x, y = w.world_to_pixel_values(ra, dec)
    x, y = np.atleast_1d(x).astype(float), np.atleast_1d(y).astype(float)
    ix, iy = np.round(x), np.round(y)
    inside = np.isfinite(x) & np.isfinite(y) & (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
    ok = np.zeros(len(x), bool)
    for n in (GRID[name][3] if name in GRID else [name]):  # data of any image there
        if n not in RAW:
            continue
        data, lw = RAW[n][:2]
        lx, ly = lw.world_to_pixel_values(ra, dec)
        jx, jy = np.round(np.atleast_1d(lx)), np.round(np.atleast_1d(ly))
        on = inside & np.isfinite(jx) & np.isfinite(jy) & (jx >= 0) & (jx < data.shape[1]) & (jy >= 0) & (jy < data.shape[0])
        ok[on] |= np.isfinite(data[jy[on].astype(int), jx[on].astype(int)])
    x[~ok], y[~ok] = np.nan, np.nan
    return [x.tolist(), y.tolist()]


def layer_info():
    """{name: [full nx, full ny, block factor, full-resolution pixel scale arcsec]} for all loaded layers (Euclid: the
    cutout at the band's native pixel size, as the local script reads it)."""
    out = {}
    for k, v in RAW.items():
        out[k] = [v[3][0], v[3][1], v[2], pixscale(k) / v[2]]
        if is_cutout(k) and k in EUCLID:
            n = euclid_url(k, EUCLID[k])[1]
            out[k] = [n, n, v[2], 2 * float(EUCLID[k][2]) * 3600 / n]
    return out


def size_report(names, ref, max_mp=0):
    """Warn when the reference grid is much larger than the smallest layer (e.g. reprojecting MIRI to NIRCam SW)."""
    ny, nx = RAW[ref][0].shape
    mp = nx * ny / 1e6
    smallest = min(RAW[n][0].size for n in names) / 1e6
    step(f'reference grid {short(ref)}: {nx}x{ny} = {mp:.1f} MP' + ('' if max_mp else f', about {mp * 0.1:.1f} GB RAM to process'))
    if mp > 1.5 * smallest:
        step(f'note: {mp / smallest:.1f}x the pixels of the smallest layer; a lower-resolution reference saves RAM')


def compose(red, green, blue, opts=None):
    """For the browser: returns (rgba bytes flipped for canvas, height, width). opts: dict, see compose_rgb."""
    opts = opts.to_py() if hasattr(opts, 'to_py') else dict(opts or {})
    rgb = compose_rgb(red, green, blue, **opts)
    ny, nx = rgb.shape[:2]
    rgba = np.empty((ny, nx, 4), np.uint8)
    rgba[..., :3] = rgb[::-1]  # FITS origin is lower-left, canvas is upper-left
    rgba[..., 3] = 255
    return rgba.tobytes(), ny, nx


def ref_grey_bytes():
    """For the browser: the grey of the reference (in no channel) of the last compose, flipped for canvas, or None."""
    g = REF_GREY.get('img')
    return None if g is None else g[::-1].tobytes()


def ref_cover_bytes():
    """For the browser: 1 where a color layer of the last compose has data (no grey there), flipped for canvas, or None."""
    c = REF_GREY.get('cover')
    return None if c is None else c[::-1].astype(np.uint8).tobytes()


def brightness_contrast(rgb, brightness=0, contrast=0):
    """Same as the page's Brightness / Contrast sliders (-100..100) on a uint8 image: contrast scales around
    mid-grey by 3 ** (contrast / 100) (1/3 to 3), brightness adds up to +-128 levels."""
    k = 3.0 ** (contrast / 100.0)
    lut = np.clip(np.floor((np.arange(256) - 127.5) * k + 127.5 + brightness * 1.28 + 0.5), 0, 255).astype(np.uint8)
    return lut[rgb]


def run_local(red, green, blue, max_mp=0, fill=True, out='color.jpg', credit='', cosmic=True, bg=True, uncal=False, **opts):
    """Stand-alone: download, process and save a jpg. max_mp=0 means full resolution. opts: see compose_rgb."""
    reset_clock()
    set_filters(opts.get('filters'))
    EUCLID.update(opts.get('euclid') or {})
    names = list(dict.fromkeys(list(red) + list(green) + list(blue)))
    ref = opts.get('ref') or names[0]  # may be in no channel: read for its grid
    for name in dict.fromkeys(names + [ref]):
        data, text, f, mask = read_sci(name, max_mp, cosmic)
        if uncal and is_miri(name):
            data = uncal_local(name, data, text, f)
        if bg_mode(bg) == 'expo' and is_miri(name):
            data = expo_local(name, data, text, f)
        _add(name, data, text, f, fill, mask, bg)
    size_report(names, ref, max_mp)
    brightness, contrast = float(opts.pop('brightness', 0) or 0), float(opts.pop('contrast', 0) or 0)
    rgb = compose_rgb(red, green, blue, **{**opts, 'fill_edges': True})  # nudges built into the reprojection
    if brightness or contrast:
        rgb = brightness_contrast(rgb, brightness, contrast)
        step(f'brightness {brightness:+g}, contrast {contrast:+g}')
    from PIL import Image
    Image.fromarray(rgb[::-1]).save(out, quality=95)
    step(f'saved {out}')
    if credit:
        _, c1, c2, _ = ref_info(ref)
        if 'CRVAL' not in credit:
            credit = credit.replace('.\nCredits', f'. CRVAL: {c1:.6f}, {c2:.6f}\nCredits', 1)
        print('\n' + credit)
