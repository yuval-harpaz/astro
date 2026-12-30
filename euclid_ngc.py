"""NGC objects in Euclid DR1 and the early release (ERO): color pictures (Jackie Branc's band mix) for Bluesky, astroboteuclid.

python euclid_ngc.py --names "NGC 1532;NGC 1540" [--out folder]   makes pictures and texts, posts nothing
python euclid_ngc.py --post   the next object of docs/euclid_ngc_list.csv, needs BWORD_EUCLID (app password); every 3 h on GitHub
ERO: cutouts of the CDS maps. DR1: ESA HiPS tiles around each object, frame 1.5 x its size. ESA's sky subtraction takes light of large galaxies away in
VIS; the removed background (BGMOD files on NASA's S3) is added back, reading only the rows and columns needed.
docs/euclid_mer_tiles.csv: centers of the DR1 MER tiles. docs/bot_euclid_posts.csv: what was posted; bot_euclid_failed.csv:
objects that failed (left out after 3 times)."""
import argparse
import csv
import datetime as dt
import io
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import get_context

import numpy as np
import requests
from astropy.io import fits
from astropy.wcs import WCS
from scipy.ndimage import binary_closing, binary_dilation, binary_opening, binary_propagation, gaussian_filter, map_coordinates, median_filter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, 'docs'))
import catalogs  # noqa: E402
import bot_common as bc  # noqa: E402
import color_lab as cl  # noqa: E402
import roman_plot as rp  # noqa: E402

HANDLE = 'astroboteuclid.bsky.social'
S3 = 'https://nasa-irsa-euclid-dr1.s3.us-east-1.amazonaws.com/'
TILES = os.path.join(HERE, 'docs', 'euclid_mer_tiles.csv')
LOG = os.path.join(HERE, 'docs', 'bot_euclid_posts.csv')
FAILED = os.path.join(HERE, 'docs', 'bot_euclid_failed.csv')
TARGETS = os.path.join(HERE, 'docs', 'targets.csv')  # objects without NGC numbers
LIST = os.path.join(HERE, 'docs', 'euclid_ngc_list.csv')
LOG_COLUMNS = ['name', 'ra', 'dec', 'size', 'pixels', 'posted', 'post', 'version', 'fix', 'circle']
VERSION = 2  # 2: missing data filled. Posts of an older version get a better picture as a reply
FIX = 'Better version: missing data filled from the other filters.'
BANDS = ('VIS', 'NISP-Y', 'NISP-J', 'NISP-H')
FRAME, MAX_SIDE, FINEST = 1.5, 3000, 0.1  # frame / object size, pixels, arcsec per pixel
NO_SIZE = 40 / 3  # arcmin: an object whose size is not known gets a picture 20 arcmin wide, and a label instead of a circle
LEAST = 0.9  # least part of the frame with data, every band
LOW_VIS_SIG, LOW_VIS_PART = 12, 0.35  # drop_low_vis: VIS this many x its noise, and below this part, under what Y predicts
LIMS, FACTOR = [.03, .98], 1.0  # factor 2 (posts until 2026-12-27) left the faint arms too dark
CREDIT = 'ESA Euclid/@ec-euclid.bsky.social/NASA/DR1-2026, CC BY-NC 3.0 IGO'
CREDIT_ERO = 'Data from ESA/Euclid/@ec-euclid.bsky.social/NASA/ERO2024'  # the wording for own processing, cosmos.esa.int/web/euclid/ero-credits
# lead scientists of the early release programs (euclid.esac.esa.int/dr/ero): ra, dec and radius (degrees) of a field, name. DR1 is one survey, without PIs
ERO_LEAD = [(49.9, 41.6, 1.5, 'J.-C. Cuillandre'),  # Perseus cluster
            (85.4, -2.3, 1.2, 'E. Martín'), (86.7, 0.1, 1.2, 'E. Martín'),  # Horsehead, M 78
            (254.3, -4.1, 1, 'D. Massari'), (265.2, -53.7, 1, 'D. Massari'),  # M 10, NGC 6397
            (114.2, 65.6, 1, 'L. Hunt'), (287.4, -63.9, 1, 'L. Hunt'), (296.2, -14.8, 1, 'L. Hunt')]  # NGC 2403, 6744, 6822
CIRCLE_SIDE = 1000
_local = threading.local()
_G = {}


def log(msg):
    print(msg, flush=True)


def get(url, tries=5, **kw):
    """requests.get that tries again; None for 404."""
    for i in range(tries):
        try:
            if not hasattr(_local, 's'):
                _local.s = requests.Session()
            r = _local.s.get(url, **{'timeout': 60, **kw})
            if r.status_code == 404:
                return None
            r.raise_for_status()
            return r
        except requests.RequestException:
            if i == tries - 1:
                raise
            time.sleep(2 * (i + 1))


def get_range(url, a, b):
    for i in range(4):
        r = get(url, headers={'Range': f'bytes={a}-{b}'})
        if r is not None and r.status_code == 206 and len(r.content) == b - a + 1:
            return r.content
        time.sleep(1 + i)
    raise RuntimeError(f'no byte range from {url}')


# ---------- the picture ----------
def plan(name, release='DR1W'):
    c = catalogs.openngc()
    c, source = c[c['label'] == name], 'OpenNGC'
    if c.empty:  # beyond NGC: planetary nebulae and others
        with open(TARGETS) as f:
            c = [t for t in csv.DictReader(f) if t['name'] == name]
        if not c:
            raise ValueError(f'{name}: not in the NGC list, nor in targets.csv')
        r, source = c[0], 'HASH' if c[0]['kind'] == 'PN' else 'Stellarium'
    else:
        r = c.iloc[0]
    size = float(r['size'] or 0)
    if not size:
        size, source = catalogs.wikipedia_size(name), 'Wikipedia'
        if not size:
            size, source = NO_SIZE, ''
        log(f'{name}: no size in OpenNGC, ' + (f'{size:g} arcmin in Wikipedia' if source else 'nor in Wikipedia: label without a circle'))
    side = size * FRAME * 60
    n = int(min(MAX_SIDE, side / FINEST))
    order = next((k for k, p in ((10, .4026), (11, .2013)) if p <= side / n * 1.02), 12)  # tiles at least as fine as the picture
    return {'name': name, 'release': release, 'ra': float(r['ra']), 'dec': float(r['dec']), 'size': size, 'size_from': source, 'n': n,
            'region': [float(r['ra']), float(r['dec']), size * FRAME / 120], 'orders': {b: order if b == 'VIS' else min(order, 11) for b in BANDS}}


def lead(p):
    """Lead scientist of the early release program that has this position, '' when none"""
    return next((n for ra, dec, rad, n in ERO_LEAD if np.hypot((p['ra'] - ra) * np.cos(np.radians(dec)), p['dec'] - dec) < rad), '') if p['release'] == 'ERO' else ''


def _tile(job):
    url, path = job
    if not os.path.exists(path):
        r = get(url)
        if r is None:
            return None
        with open(path + '.part', 'wb') as f:
            f.write(r.content)
        os.replace(path + '.part', path)
    return path


def _rows(a):
    region, n, k, r0, r1 = a
    keys, stack = _G['keys'], _G['stack']
    acc, ws = np.zeros((r1 - r0, n), 'f4'), np.zeros((r1 - r0, n), 'f4')
    for t, i, j, w in cl._hpx_corners(region, n, k, np.arange(r0, r1)):
        x = np.searchsorted(keys, t)
        x[(x >= len(keys)) | (keys[np.minimum(x, len(keys) - 1)] != t)] = len(keys)
        v = stack[x, i, j]
        ok = np.isfinite(v)
        acc += np.where(ok, v * w, 0)
        ws += np.where(ok, w, 0)
    with np.errstate(all='ignore'):
        return r0, np.where(ws > .25, acc / ws, np.nan)


def cutout(p, band, folder):
    """A band of the early release: CDS makes the cutout of its map, on the same grid"""
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, f'{band}_{p["n"]}.fits')
    ra, dec, half = p['region']
    q = dict(hips=cl.euclid_hips(f'Euclid-ERO_{band}.fits'), ra=f'{ra:.6f}', dec=f'{dec:.6f}', fov=f'{2 * half:.6f}', width=p['n'], height=p['n'], projection='TAN', format='fits')
    if not os.path.exists(path):
        r = get(cl.HIPS2FITS, params=q, timeout=300)
        if r is None:
            raise RuntimeError(f'{p["name"]}: no {band} cutout')
        with open(path + '.part', 'wb') as f:
            f.write(r.content)
        os.replace(path + '.part', path)
    return cl.euclid_rim(cl.euclid_missing(fits.getdata(path, memmap=False)))


def band_image(p, band, folder):
    """The band on the picture's grid, first row at the bottom, nan = no data."""
    k, n = p['orders'][band], p['n']
    d = os.path.join(folder, 'tiles', f'{band}_{k}' if p['release'] == 'DR1W' else f'{p["release"]}_{band}_{k}')
    os.makedirs(d, exist_ok=True)
    ids = [int(t) for t in cl.euclid_tile_list(p['region'], n, k)]
    base = cl.euclid_hips(f'Euclid-{p["release"]}_{band}.fits')  # DR1W wide survey, DR1D deep fields
    with ThreadPoolExecutor(8) as ex:
        paths = list(ex.map(_tile, [(cl.hpx_tile_url(base, k, t), os.path.join(d, f'{t}.fits')) for t in ids]))
    have = sorted((t, f) for t, f in zip(ids, paths) if f)
    if not have:
        raise RuntimeError(f'{p["name"]}: no {band} tiles')
    stack = np.full((len(have) + 1, 512, 512), np.nan, 'f4')
    for i, (_, f) in enumerate(have):
        stack[i] = cl.euclid_rim(cl.euclid_missing(fits.getdata(f, memmap=False)))
    _G.update(keys=np.array([t for t, _ in have]), stack=stack)
    out = np.full((n, n), np.nan, 'f4')
    with get_context('fork').Pool(min(8, os.cpu_count() or 2)) as pool:
        for r0, a in pool.imap_unordered(_rows, [(p['region'], n, k, q, min(n, q + 32)) for q in range(0, n, 32)]):
            out[r0:r0 + len(a)] = a
    _G.clear()
    return out


def _around(a, ok, s):
    """Mean of the valid pixels around each pixel, and how much of them there is"""
    w = gaussian_filter(ok.astype('f4'), s)
    with np.errstate(all='ignore'):
        return gaussian_filter(np.where(ok, a, 0).astype('f4'), s) / w, w


def drop_low_vis(m):
    """Patches of VIS far below what NISP Y says (masked pixels that had the background subtracted: dark rectangles, stripes,
    dots, e.g. NGC 7793) are missing too: much darker than the usual VIS / Y ratio predicts, both in noise and in proportion,
    so dust lanes stay. In place. -> part dropped"""
    v, y = m['VIS'], m['NISP-Y']
    ok = np.isfinite(v) & np.isfinite(y)
    if ok.sum() < 1000:
        return 0.0
    hi = ok & (y > np.percentile(y[ok][::7], 90))
    k = float(np.median(v[hi] / y[hi]))
    s = v[::5, ::5]
    s = s[np.isfinite(s)]
    sky = np.median(s)
    noise = 1.4826 * np.median(np.abs(s - sky))
    vm, ym = median_filter(np.nan_to_num(v, nan=sky), 9), median_filter(np.nan_to_num(y, nan=0), 9)
    r, box = vm - k * ym, np.ones((5, 5), bool)
    seed = binary_opening((r < -LOW_VIS_SIG * noise) & (vm < LOW_VIS_PART * k * ym), box)
    # the patch goes on where a bright galaxy behind it keeps it above that part: grown through what is far below in noise only
    low = binary_propagation(seed, mask=seed | binary_opening(r < -LOW_VIS_SIG * noise, box[:3, :3]))  # 3 x 3: thin stripes too
    low = binary_dilation(binary_closing(low, box), iterations=3)
    v[low] = np.nan
    return float(low.mean())


def drop_faint(m):
    """The maps were resampled with the zeros of missing pixels in, so pixels next to a hole, or where a hole was tiny, are too faint.
    In the infrared bands: missing too, 2 pixels around each hole and the dark specks on bright ground that VIS does not have. In place."""
    v = m['VIS']
    vis_dip = v < .85 * median_filter(np.nan_to_num(v), 5)
    for b in BANDS[1:]:
        a = m[b]
        bad = binary_dilation(np.isnan(a), iterations=2)
        a[bad] = np.nan
        x = np.nan_to_num(a)
        med = median_filter(x, 7)
        sky, noise = np.percentile(x[::5, ::5], [50, 16])
        dip = (med > sky + 8 * (sky - noise)) & (a < .8 * med) & ~vis_dip
        a[binary_dilation(dip, iterations=1)] = np.nan


def fill_holes(m):
    """Missing pixels of a band are painted from the nearest band that has them, scaled to the ratio of the two bands around the hole
    (in the mix two bands share a color, so a hole in one of them is a colored scar). In place. -> part filled per band"""
    near = {'NISP-H': ('NISP-J', 'NISP-Y', 'VIS'), 'NISP-J': ('NISP-H', 'NISP-Y', 'VIS'), 'NISP-Y': ('NISP-J', 'NISP-H', 'VIS'), 'VIS': ('NISP-Y', 'NISP-J', 'NISP-H')}
    good = {b: np.isfinite(a) for b, a in m.items()}
    new, part = {}, {}
    for b, a in m.items():
        out, todo = a.copy(), ~good[b]
        for r in near[b] + (None,):  # None: missing in all bands, the surroundings only
            if not todo.any():
                break
            both = good[b] & good[r] if r else good[b]
            if both.sum() < 1000:
                continue
            if r:  # the usual ratio, where the light around is too faint to tell
                hi = both & (m[r] > np.percentile(m[r][both][::7], 90))
                usual = float(np.median(a[hi] / m[r][hi]))
            for s in (3, 8, 24, 60):  # the closest surroundings that have enough valid pixels
                do = todo & good[r] if r else todo
                if not do.any():
                    break
                ys, xs = np.nonzero(do)
                q = np.s_[max(0, ys.min() - 4 * s):ys.max() + 4 * s + 1, max(0, xs.min() - 4 * s):xs.max() + 4 * s + 1]
                am, w = _around(a[q], both[q], s)
                do = do[q] & (w > (.2 if s < 60 else .01))
                if r:
                    rm, _ = _around(m[r][q], both[q], s)
                    with np.errstate(all='ignore'):
                        k = np.clip(np.nan_to_num(am / rm, nan=usual), usual / 3, usual * 3)
                    v = am + (m[r][q] - rm) * k
                else:
                    v = am
                out[q][do] = v[do]
                todo[q][do] = False
        new[b], part[b] = out, float((~good[b] & np.isfinite(out)).mean())
    m.update(new)
    return part


def mer_tiles():
    with open(TILES) as f:
        return [(r['tile'], float(r['ra']), float(r['dec'])) for r in csv.DictReader(f)]


def removed_light(p):
    """VIS background that ESA subtracted, on the picture's grid, 0 around the object. -> image, distance from the center in object radii"""
    n, (ra0, dec0, half) = p['n'], p['region']
    yy, xx = np.mgrid[:n, :n]
    ra, dec = WCS(fits.Header.fromstring(cl.euclid_header(p['region'], n))).pixel_to_world_values(xx, yy)
    out = np.full((n, n), np.nan, 'f4')
    near = sorted((np.hypot(((a - ra0 + 180) % 360 - 180) * np.cos(np.radians(dec0)), d - dec0), t) for t, a, d in mer_tiles())
    used, size = [], 0
    for dist, t in near:
        if dist > 1.5 * (.3 + half) or np.isfinite(out).all():
            break
        r = get(S3, params={'list-type': 2, 'prefix': f'dr1/MER/{t}/VIS/'})
        keys = sorted(re.findall('<Key>([^<]*BGMOD-VIS[^<]*)', r.text)) if r is not None else []
        if not keys:
            continue
        url = S3 + keys[-1]
        head = get_range(url, 0, 2880 * 40 - 1)
        end = re.search(rb'END {77}', head).start()
        start = (end // 2880 + 1) * 2880
        h = fits.Header.fromstring(head[:start].decode('ascii'))
        nx, ny = h['NAXIS1'], h['NAXIS2']
        w = WCS(naxis=2)
        w.wcs.ctype = 'RA---TAN', 'DEC--TAN'
        w.wcs.crval, w.wcs.crpix, w.wcs.cdelt = (h['CRVAL1'], h['CRVAL2']), (h['CRPIX1'], h['CRPIX2']), (h['CD1_1'], h['CD2_2'])
        x, y = w.world_to_pixel_values(ra, dec)
        need = np.isnan(out) & (x >= 0) & (x <= nx - 1) & (y >= 0) & (y <= ny - 1)
        if not need.any():
            continue
        x0, x1 = max(0, int(x[need].min()) - 40), min(nx, int(x[need].max()) + 41)
        y0, y1 = max(0, int(y[need].min()) - 40), min(ny, int(y[need].max()) + 41)
        s = max(4, (y1 - y0) // 600)  # the background is smooth: every s-th row and column

        def row(q):
            b = get_range(url, start + (q * nx + x0) * 4, start + (q * nx + x1) * 4 - 1)
            return np.frombuffer(b, '>f4').astype('f4')[::s]
        ys = np.arange(y0, y1, s)
        with ThreadPoolExecutor(16) as ex:
            d = np.array(list(ex.map(row, ys)))
        size += len(ys) * (x1 - x0) * 4
        out[need] = map_coordinates(d, [(y[need] - y0) / s, (x[need] - x0) / s], order=1, mode='nearest')
        used.append(t)
    r = np.hypot(xx - n / 2, yy - n / 2) / (n / 2 / FRAME)
    miss = np.isnan(out).mean()
    log(f'  background: tiles {", ".join(used) or "none"}, {size / 1e6:.0f} MB, not covered {miss:.1%}')
    if miss > .02:
        raise RuntimeError(f'{p["name"]}: background covers only {1 - miss:.0%} of the picture')
    return np.nan_to_num(out - np.nanmedian(out[r > 1.2])), r


def circles(rgb, p):
    """A small copy with a circle for each NGC / IC object in the picture. rgb: first row at the bottom -> jpg, (width, height), text, alt"""
    from matplotlib import font_manager
    from PIL import Image, ImageDraw, ImageFont
    c = catalogs.openngc()[['label', 'ra', 'dec', 'size']]
    if p['name'] not in set(c['label']):
        c.loc[len(c)] = [p['name'], p['ra'], p['dec'], p['size']]
    x, y = WCS(fits.Header.fromstring(cl.euclid_header(p['region'], p['n']))).world_to_pixel_values(c['ra'].astype(float), c['dec'].astype(float))
    near = (np.abs(c['dec'].astype(float) - p['dec']) < 1).values & np.isfinite(x) & np.isfinite(y)
    k = CIRCLE_SIDE / p['n']
    marks = []
    for i in np.nonzero(near)[0]:
        name, size = c['label'].iloc[i], float(c['size'].iloc[i] or 0)
        if name == p['name']:
            size = p['size'] if p['size_from'] else 0
        if name == p['name'] or (size > 0 and 0 <= x[i] < p['n'] and 0 <= y[i] < p['n']):
            marks.append((name != p['name'], -size, name, x[i] * k, (p['n'] - 1 - y[i]) * k, size, size * 60 / (p['region'][2] * 7200) * CIRCLE_SIDE / 2))
    marks = sorted(marks)[:6]
    im = Image.fromarray(np.ascontiguousarray(rgb[::-1])).resize((CIRCLE_SIDE, CIRCLE_SIDE), Image.LANCZOS)
    d, font = ImageDraw.Draw(im), ImageFont.truetype(font_manager.findfont('DejaVu Sans'), 24)
    for *_, name, x, y, size, rad in marks:
        rad = max(rad, 8)
        for w, color in ((5, 'black'), (2, 'cyan')) if size else ():
            d.ellipse([x - rad - w // 2, y - rad - w // 2, x + rad + w // 2, y + rad + w // 2], outline=color, width=w)
        a, b, e, g = d.textbbox((0, 0), name, font=font, stroke_width=2)
        ty = y - (b + g) / 2 if not size else next((q for q in (y - rad - 34, y + rad + 6) if 4 < q < im.height - 34), y - 12)
        d.text((min(max(x - (e - a) / 2, 4), im.width - (e - a) - 6), min(max(ty, 4), im.height - 34)), name, font=font, fill='cyan', stroke_width=2, stroke_fill='black')
    buf = io.BytesIO()
    im.save(buf, 'JPEG', quality=92)
    marks, bare = [m for m in marks if m[5]], [m for m in marks if not m[5]]
    sizes = ', '.join(f'{m[2]} {m[5]:g}′' for m in marks)
    text = f"{'Circles' if len(marks) > 1 else 'Circle'}: position and size in the {p['size_from'] if p['size_from'] in ('HASH', 'Stellarium') else 'OpenNGC'} catalog ({sizes})." if marks else ''
    if p['size_from'] == 'Wikipedia':
        text += f" The size of {p['name']} is from Wikipedia."
    if bare:
        text = f"{p['name']}: the label is at its position in the OpenNGC catalog, which gives no size. {text}".strip()
    return buf.getvalue(), im.size, text, 'The same picture, smaller, with ' + ' and '.join(
        ([f"a label at the center of {p['name']}"] if bare else []) + ([f'{sizes} marked by circles'] if marks else [])) + '.'


def make(name, folder, release='DR1W'):
    """-> dict: data (jpg), shape (width, height), text, alt, the same for the circle, plan"""
    t0 = time.time()
    p = plan(name, release)
    d = os.path.join(folder, name.replace(' ', ''))
    log(f'{name}: {p["size"]:g} arcmin, {p["n"]} px')
    t = time.time()
    if release == 'ERO':  # slow server: all bands at once
        with ThreadPoolExecutor(4) as ex:
            m = dict(zip(BANDS, ex.map(lambda b: cutout(p, b, d), BANDS)))
    else:
        m = {b: band_image(p, b, d) for b in BANDS}
    part = {b: float(np.isfinite(a).mean()) for b, a in m.items()}
    log(f'  bands {time.time() - t:.0f} s, with data: ' + ', '.join(f'{b} {v:.1%}' for b, v in part.items()))
    if min(part.values()) < LEAST:
        raise RuntimeError(f'{name}: too little data')
    t = time.time()
    if release == 'ERO':  # no files of the subtracted background
        back = None
    else:
        back, r = removed_light(p)
    if back is not None:
        left = np.nansum(m['VIS'][r < 1] - np.nanmedian(m['VIS'][r > 1.2]))
        log(f'  background {time.time() - t:.0f} s, part of the VIS light that was removed: {back[r < 1].sum() / (back[r < 1].sum() + left):.1%}')
        m['VIS'] += back
    log(f'  VIS far below Y (masked, then background subtracted): {drop_low_vis(m):.2%}')
    drop_faint(m)
    log('  holes filled: ' + ', '.join(f'{b} {v:.2%}' for b, v in fill_holes(m).items()))
    t = time.time()
    header = cl.euclid_header(p['region'], p['n'])
    files = [f'Euclid-DR1W_{b}.fits' for b in reversed(BANDS)]
    for f in files:
        cl._add(f, m.pop(f[12:-5]), header, 1, True, None, 'off')
    edge = (1 - 1 / FRAME) / 2
    rgb = cl.compose_rgb([], [], files, method='euclid', lims=LIMS, factor=FACTOR, area=[edge, 1 - edge, edge, 1 - edge],
                         euclid={f: p['region'] for f in files}, align='sky', grey=False)  # grey: zeros of strong colors would count as missing
    cl.clear()
    small, data = rp.bsky_jpg(rgb[2:-2, 2:-2])  # the outermost row can be bad
    size = small.shape[1], small.shape[0]
    ero = release == 'ERO'
    text = f'{bc.head("Euclid", name, p["ra"], p["dec"])}\nFilters: VIS + NISP Y, J, H.{" Early release (2024)." if ero else ""}\n' + \
           (f'Lead scientist: {lead(p)}\n' if lead(p) else '') + 'Color method: @jackiebranc.com\n' + \
           (CREDIT_ERO if ero else f'Credit: {CREDIT}')
    done = 'pixels without data were filled from the other filters.'
    alt = f'Euclid color picture of {name}, {p["size"] * FRAME:.1f} arcminutes wide, north up, from visible (VIS) and near-infrared (Y, J, H) images. ' + \
          (done.capitalize() if ero else f'Light that the sky subtraction had removed from the visible image was added back, and {done}')
    c_data, c_shape, c_text, c_alt = circles(small, p)
    base = os.path.join(folder, name.replace(' ', ''))
    with open(base + '.jpg', 'wb') as f:
        f.write(data)
    with open(base + '_circle.jpg', 'wb') as f:
        f.write(c_data)
    with open(base + '.txt', 'w') as f:
        f.write(f'{text}\n\nALT: {alt}\n\nREPLY: {c_text}\n\nALT: {c_alt}\n')
    log(f'  color {time.time() - t:.0f} s, jpg {size[0]}x{size[1]}, {len(data) / 1e6:.2f} MB; all {time.time() - t0:.0f} s')
    return {'data': data, 'shape': size, 'text': text, 'alt': alt, 'plan': p, 'circle': c_data, 'circle_shape': c_shape, 'circle_text': c_text, 'circle_alt': c_alt}


# ---------- Bluesky ----------
def login():
    from atproto import Client
    c = Client()
    c.login(HANDLE, os.environ['BWORD_EUCLID'])
    return c


def read_csv(path):
    if not os.path.exists(path):
        return []
    with open(path, newline='') as f:
        return [{k: r.get(k) or '' for k in r} for r in csv.DictReader(f)]


def write_csv(path, columns, rows):
    with open(path + '.part', 'w', newline='') as f:
        w = csv.DictWriter(f, columns, restval='', lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    os.replace(path + '.part', path)


def now():
    return dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%d %H:%M')


def link(uri):
    return f'https://bsky.app/profile/{HANDLE}/post/{uri.split("/")[-1]}'


def recent(client):
    """The account's last 100 posts: a run may stop between a post and its log"""
    r = client.com.atproto.repo.list_records({'repo': client.me.did, 'collection': 'app.bsky.feed.post', 'limit': 100})
    return [{'url': link(x.uri), 'text': x.value.text, 'parent': link(x.value.reply.parent.uri) if x.value.reply else ''} for x in r.records]


def with_mentions(client, text):
    """#word -> a tag, @handle -> a mention that links to the account (plain text when the handle is not found)"""
    from atproto import client_utils
    tb = client_utils.TextBuilder()
    for part in re.split(r'(@[\w.-]+\w|#\w+)', text):
        did = None
        if part.startswith('#'):
            tb.tag(part, part[1:])
            continue
        if part.startswith('@'):
            try:
                did = client.resolve_handle(part[1:]).did
            except Exception as e:
                log(f'  {part}: {e!r}'[:200])
        if did:
            tb.mention(part, did)
        elif part:
            tb.text(part)
    return tb


def send(client, text, data, size, alt, parent=''):
    """A post with a picture, or a reply under parent (url) -> its url"""
    from atproto import models
    ref = None
    if parent:
        # from the account's storage: get_posts does not know a post of the last seconds yet
        p = client.com.atproto.repo.get_record({'repo': client.me.did, 'collection': 'app.bsky.feed.post', 'rkey': parent.split('/')[-1]})
        this = models.ComAtprotoRepoStrongRef.Main(uri=p.uri, cid=p.cid)
        ref = models.AppBskyFeedPost.ReplyRef(root=p.value.reply.root if p.value.reply else this, parent=this)
    a = client.send_image(text=with_mentions(client, text), image=data, image_alt=alt, reply_to=ref,
                          image_aspect_ratio=models.AppBskyEmbedDefs.AspectRatio(width=size[0], height=size[1]))
    log(f'  posted {link(a.uri)}')
    return link(a.uri)


def send_once(client, seen, start, parent, *args):
    """send, unless a post that starts so (and has this parent) is there already"""
    old = next((x['url'] for x in seen if x['text'].startswith(start) and x['parent'] == parent), None)
    return old or send(client, *args, parent=parent)


def publish(client, seen, rows, name, out, release, row=None):
    """A new object: the picture, and the circle as a reply. row: posted before with the first version, whose missing data were not filled:
    the better picture is a reply under it, and the circle goes under that."""
    r = make(name, out, release)
    p = r['plan']
    if row is None:
        row = {'name': name, 'ra': p['ra'], 'dec': p['dec'], 'size': p['size'], 'pixels': p['n']}
        row['post'] = send_once(client, seen, (bc.head('Euclid', name, p['ra'], p['dec']), f'{name}\n'), '', r['text'], r['data'], r['shape'], r['alt'])
        row['posted'] = now()
        rows.append(row)
    else:
        row['fix'] = send_once(client, seen, FIX, row['post'], f"{FIX}\n{r['text']}", r['data'], r['shape'], r['alt'])
    row['version'] = VERSION
    write_csv(LOG, LOG_COLUMNS, rows)
    circle(client, seen, rows, row, r)


def circle(client, seen, rows, row, r):
    row['circle'] = send_once(client, seen, 'Circle', row.get('fix') or row['post'], r['circle_text'], r['circle'], r['circle_shape'], r['circle_alt'])
    write_csv(LOG, LOG_COLUMNS, rows)


def run_loop(client, out):
    """Repairs what is missing under older posts, then posts the next object of the list. -> names that failed"""
    rows, seen, failed = read_csv(LOG), recent(client), []
    queue = read_csv(LIST)
    release = {q['name']: q['release'] for q in queue}
    for row in list(rows):
        try:
            if row.get('version') != str(VERSION):
                publish(client, seen, rows, row['name'], out, release[row['name']], row)
            elif not row.get('circle'):
                circle(client, seen, rows, row, make(row['name'], out, release[row['name']]))
        except Exception as e:
            log(f"{row['name']} repair FAILED: {e!r}")
            failed.append(row['name'])
    bad = read_csv(FAILED)
    tries = {n: sum(b['name'] == n for b in bad) for n in {b['name'] for b in bad}}
    done = {r['name'] for r in rows}
    todo = [q['name'] for q in queue if q['name'] not in done and tries.get(q['name'], 0) < 3]
    todo.sort(key=lambda n: tries.get(n, 0))  # those that failed before come last
    log(f'{len(todo)} objects left')
    for name in todo[:3]:
        try:
            publish(client, seen, rows, name, out, release[name])
            break
        except Exception as e:
            log(f'{name} FAILED: {e!r}')
            failed.append(name)
            if any(r['name'] == name for r in rows):
                break  # it is posted, the next run adds the circle
            bad.append({'name': name, 'time': now(), 'error': repr(e)[:200]})
            write_csv(FAILED, ['name', 'time', 'error'], bad)
    return failed


def main():
    a = argparse.ArgumentParser()
    a.add_argument('--names', default='', help='make only these pictures, separated by ; nothing is posted')
    a.add_argument('--post', action='store_true', help='repair older posts and post the next object of the list')
    a.add_argument('--out', default='euclid_out')
    a = a.parse_args()
    os.makedirs(a.out, exist_ok=True)
    failed = []
    if a.post:
        failed = run_loop(login(), a.out)
    release = {q['name']: q['release'] for q in read_csv(LIST)}
    for name in dict.fromkeys(' '.join(x.split()) for x in a.names.split(';') if x.strip()):
        try:
            make(name, a.out, release.get(name, 'DR1W'))
        except Exception as e:  # the others go on
            log(f'{name} FAILED: {e!r}')
            failed.append(name)
    if failed:
        sys.exit('failed: ' + ', '.join(failed))


if __name__ == '__main__':
    main()
