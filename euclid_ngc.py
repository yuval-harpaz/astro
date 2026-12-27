"""NGC objects in Euclid DR1: color pictures (Jackie Branc's band mix) for Bluesky, astroboteuclid.

python euclid_ngc.py [--names "NGC 1532;NGC 1540"] [--post] [--out folder]
Without --post only the pictures and their texts are made. --post needs BWORD_EUCLID (app password).
Pixels: ESA HiPS tiles around each object, frame 1.5 x its size. ESA's sky subtraction takes light of large galaxies away in
VIS; the removed background (BGMOD files on NASA's S3) is added back, reading only the rows and columns needed.
docs/euclid_mer_tiles.csv: centers of the DR1 MER tiles. docs/bot_euclid_posts.csv: what was posted."""
import argparse
import csv
import datetime as dt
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
from scipy.ndimage import map_coordinates

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, 'docs'))
import catalogs  # noqa: E402
import color_lab as cl  # noqa: E402
import roman_plot as rp  # noqa: E402

TRIAL = 'NGC 1532;NGC 1566;NGC 1559;NGC 1288;NGC 1356;NGC 1540'
HANDLE = 'astroboteuclid.bsky.social'
S3 = 'https://nasa-irsa-euclid-dr1.s3.us-east-1.amazonaws.com/'
TILES = os.path.join(HERE, 'docs', 'euclid_mer_tiles.csv')
LOG = os.path.join(HERE, 'docs', 'bot_euclid_posts.csv')
LOG_COLUMNS = ['name', 'ra', 'dec', 'size', 'pixels', 'posted', 'post']
BANDS = ('VIS', 'NISP-Y', 'NISP-J', 'NISP-H')
FRAME, MAX_SIDE, FINEST = 1.5, 3000, 0.1  # frame / object size, pixels, arcsec per pixel
LEAST = 0.9  # least part of the frame with data, every band
LIMS = [.03, .98]
CREDIT = 'ESA Euclid/Euclid Consortium/NASA/DR1-2026, CC BY-NC 3.0 IGO'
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
            r = _local.s.get(url, timeout=60, **kw)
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
def plan(name):
    c = catalogs.openngc()
    c = c[c['label'] == name]
    if c.empty:
        raise ValueError(f'{name}: not in the NGC list')
    r = c.iloc[0]
    size = float(r['size'])
    side = size * FRAME * 60
    n = int(min(MAX_SIDE, side / FINEST))
    order = next((k for k, p in ((10, .4026), (11, .2013)) if p <= side / n * 1.02), 12)  # tiles at least as fine as the picture
    return {'name': name, 'ra': float(r['ra']), 'dec': float(r['dec']), 'size': size, 'n': n,
            'region': [float(r['ra']), float(r['dec']), size * FRAME / 120], 'orders': {b: order if b == 'VIS' else min(order, 11) for b in BANDS}}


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


def band_image(p, band, folder):
    """The band on the picture's grid, first row at the bottom, nan = no data."""
    k, n = p['orders'][band], p['n']
    d = os.path.join(folder, 'tiles', f'{band}_{k}')
    os.makedirs(d, exist_ok=True)
    ids = [int(t) for t in cl.euclid_tile_list(p['region'], n, k)]
    base = cl.euclid_hips(f'Euclid-DR1W_{band}.fits')
    with ThreadPoolExecutor(8) as ex:
        paths = list(ex.map(_tile, [(cl.hpx_tile_url(base, k, t), os.path.join(d, f'{t}.fits')) for t in ids]))
    have = sorted((t, f) for t, f in zip(ids, paths) if f)
    if not have:
        raise RuntimeError(f'{p["name"]}: no {band} tiles')
    stack = np.full((len(have) + 1, 512, 512), np.nan, 'f4')
    for i, (_, f) in enumerate(have):
        stack[i] = cl.euclid_missing(fits.getdata(f, memmap=False))
    _G.update(keys=np.array([t for t, _ in have]), stack=stack)
    out = np.full((n, n), np.nan, 'f4')
    with get_context('fork').Pool(min(8, os.cpu_count() or 2)) as pool:
        for r0, a in pool.imap_unordered(_rows, [(p['region'], n, k, q, min(n, q + 32)) for q in range(0, n, 32)]):
            out[r0:r0 + len(a)] = a
    _G.clear()
    return out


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


def make(name, folder):
    """-> jpg bytes, (width, height), text, alt, plan"""
    t0 = time.time()
    p = plan(name)
    d = os.path.join(folder, name.replace(' ', ''))
    log(f'{name}: {p["size"]:g} arcmin, {p["n"]} px')
    t = time.time()
    m = {b: band_image(p, b, d) for b in BANDS}
    part = {b: float(np.isfinite(a).mean()) for b, a in m.items()}
    log(f'  bands {time.time() - t:.0f} s, with data: ' + ', '.join(f'{b} {v:.1%}' for b, v in part.items()))
    if min(part.values()) < LEAST:
        raise RuntimeError(f'{name}: too little data')
    t = time.time()
    back, r = removed_light(p)
    left = np.nansum(m['VIS'][r < 1] - np.nanmedian(m['VIS'][r > 1.2]))
    log(f'  background {time.time() - t:.0f} s, part of the VIS light that was removed: {back[r < 1].sum() / (back[r < 1].sum() + left):.1%}')
    m['VIS'] += back
    t = time.time()
    header = cl.euclid_header(p['region'], p['n'])
    files = [f'Euclid-DR1W_{b}.fits' for b in reversed(BANDS)]
    for f in files:
        cl._add(f, m.pop(f[12:-5]), header, 1, True, None, 'off')
    edge = (1 - 1 / FRAME) / 2
    rgb = cl.compose_rgb([], [], files, method='euclid', lims=LIMS, area=[edge, 1 - edge, edge, 1 - edge],
                         euclid={f: p['region'] for f in files}, align='sky')
    cl.clear()
    small, data = rp.bsky_jpg(rgb[2:-2, 2:-2])  # the outermost row can be bad
    size = small.shape[1], small.shape[0]
    text = f'{name}\n{p["ra"]:.3f} {p["dec"]:.3f}\nEuclid VIS + NISP Y, J, H\nColor method: Jackie Branc\nCredit: {CREDIT}'
    alt = f'Euclid color picture of {name}, {p["size"] * FRAME:.1f} arcminutes wide, north up, from visible (VIS) and near-infrared (Y, J, H) images. ' \
          'Light that the sky subtraction had removed from the visible image was added back.'
    base = os.path.join(folder, name.replace(' ', ''))
    with open(base + '.jpg', 'wb') as f:
        f.write(data)
    with open(base + '.txt', 'w') as f:
        f.write(f'{text}\n\nALT: {alt}\n')
    log(f'  color {time.time() - t:.0f} s, jpg {size[0]}x{size[1]}, {len(data) / 1e6:.2f} MB; all {time.time() - t0:.0f} s')
    return data, size, text, alt, p


# ---------- Bluesky ----------
def login():
    from atproto import Client
    c = Client()
    c.login(HANDLE, os.environ['BWORD_EUCLID'])
    return c


def posted(client):
    """Names in the log or in the account's last 100 posts (a run may stop before its log is pushed)."""
    names = set()
    if os.path.exists(LOG):
        with open(LOG) as f:
            names = {r['name'] for r in csv.DictReader(f)}
    r = client.com.atproto.repo.list_records({'repo': client.me.did, 'collection': 'app.bsky.feed.post', 'limit': 100})
    return names | {x.value.text.split('\n')[0].strip() for x in r.records}


def post(client, data, size, text, alt, p):
    from atproto import models
    a = client.send_image(text=text, image=data, image_alt=alt, image_aspect_ratio=models.AppBskyEmbedDefs.AspectRatio(width=size[0], height=size[1]))
    url = f'https://bsky.app/profile/{HANDLE}/post/{a.uri.split("/")[-1]}'
    new = not os.path.exists(LOG)
    with open(LOG, 'a', newline='') as f:
        w = csv.writer(f)
        if new:
            w.writerow(LOG_COLUMNS)
        w.writerow([p['name'], p['ra'], p['dec'], p['size'], p['n'], dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%d %H:%M'), url])
    log(f'  posted {url}')


def main():
    a = argparse.ArgumentParser()
    a.add_argument('--names', default=TRIAL, help='separated by ;')
    a.add_argument('--post', action='store_true')
    a.add_argument('--out', default='euclid_out')
    a = a.parse_args()
    names = list(dict.fromkeys(' '.join(x.split()) for x in a.names.split(';') if x.strip()))
    client = login() if a.post else None  # a wrong password shows before the work
    done = posted(client) if client else set()
    os.makedirs(a.out, exist_ok=True)
    failed = []
    for name in names:
        if name in done:
            log(f'{name}: already posted')
            continue
        try:
            result = make(name, a.out)
            if client:
                post(client, *result)
        except Exception as e:  # the others go on
            log(f'{name} FAILED: {e!r}')
            failed.append(name)
    if failed:
        sys.exit('failed: ' + ', '.join(failed))


if __name__ == '__main__':
    main()
