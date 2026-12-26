"""
Mosaics of the NGC objects in older Roman data, made on this computer and posted to Bluesky one by one. The GitHub bot
(roman_news.py) posts new fields only; objects in fields it has announced are left out here.

    python roman_ngc.py queue                   # find the objects, write the queue (keeps what is already made)
    python roman_ngc.py make --only "NGC 300"   # make one picture; make -n 3: the next three; make: all
    python roman_ngc.py status                  # how many are made, in line, posted
    python roman_ngc.py post                    # post the next picture and stop
    python roman_ngc.py post --every 3          # one every 3 hours until none are left

The pictures stay in OUT, the data files are deleted as soon as they are read. Look at the pictures before posting: one whose
jpg is deleted is not posted. Posts are listed in docs/bot_roman_posts.csv with those of the bot; the 'objects' column is
filled only for these. Needs asdf, lz4 (make) and BWORD_ROMAN (post).
"""
import argparse
import datetime as dt
import fcntl
import io
import os
import pickle
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import matplotlib
import numpy as np
import pandas as pd
from scipy import ndimage

import roman_news as rn

sys.path.insert(0, os.path.join(rn.HERE, 'docs'))
import color_lab as cl  # noqa: E402

matplotlib.use('Agg')

OUT = '/media/yuval/PNY/Roman/ngc_posts'
QUEUE = os.path.join(OUT, 'queue.csv')
TMP = os.path.join(OUT, 'work')  # the downloads and mosaics of the picture being made: on the disk, not in memory
STEP = rn.TILE_STEP * rn.PIXEL / 3600  # degrees between tiles
WIDER = 1.1  # the circle of an object, this much wider, fits in its picture (2 x 2 to 5 x 5 tiles; larger objects: their middle)
AGAIN = ('NGC 1433',)  # posted by the bot, but cut: once more
CIRCLE_SIDE = 1000  # pixels, the picture of the reply
CLUSTERS = ('OpC', 'GlC')  # stars all over: no gradients by detector, matched with planes
NEBULOUS = ('M 42', 'NGC 1977', 'NGC 1980', 'NGC 1981', 'NGC 3293', 'NGC 3324')  # listed as clusters, but in nebulae
MOST_FILES = 50  # per filter: in memory at the same time, about 150 MB each
MOST_VISITS = 8  # files of a tile and filter, when it takes so many to fill it
LOOK = 60  # visits of a program whose thumbnails are compared, per tile and filter
SEEN = 0.4  # least part of an object with data: tiles may be mostly empty
HOLE = 400  # pixels of the mosaic: larger gaps in the data are left black
COLUMNS = ['name', 'objects', 'otype', 'size', 'ra', 'dec', 'side', 'filters', 'proposal_id', 'title', 'target', 'field',
           'released', 'files', 'tiles', 'image', 'width', 'height', 'text', 'alt', 'status', 'made', 'minutes', 'post', 'reply', 'note', 'tries', 'posted', 'post_tries', 'fix_of']
# fix_of: the post with a faulty picture; the new one goes under it, as a reply; 'held' until it was looked at (then: made)
TRIES = 4  # starts of a picture, stops of the computer included; and of a post
REMOTE = 'origin'  # the posts list is pushed there


# ---------- queue ----------
def read_queue():
    if os.path.isfile(QUEUE):
        return pd.read_csv(QUEUE, dtype=str, keep_default_na=False).reindex(columns=COLUMNS, fill_value='')
    return pd.DataFrame(columns=COLUMNS)


def update(name, **values):
    """Change one row of the queue; several runs may do this at the same time."""
    with open(QUEUE + '.lock', 'w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        q = read_queue()
        for k, v in values.items():
            q.loc[q['name'] == name, k] = str(v)
        with open(QUEUE + '.part', 'w') as f:
            q.to_csv(f, index=False)
            f.flush()
            os.fsync(f.fileno())  # whole on the disk also when the power goes
        os.replace(QUEUE + '.part', QUEUE)


def all_tiles():
    """Every level-3 file in the lists on Hugging Face, with its list (file), filter, visit; the index of the lists."""
    idx = pd.read_csv(io.BytesIO(rn.hf_get('index.csv')), dtype=str, keep_default_na=False)
    idx = idx[idx['level'] == '3'].set_index('file')

    def one(f):
        return pd.read_csv(io.BytesIO(rn.hf_get(f)), dtype={'v': str}).assign(file=f)
    with ThreadPoolExecutor(6) as ex:
        t = pd.concat(ex.map(one, idx.index), ignore_index=True)
    c = t['obs_id'].map(rn.cell_of)
    t = t[c.notna()].assign(visit=c.str[0], filt=c.str[4], v=t['v'].fillna('')).dropna(subset=['ra', 'dec'])
    return t.assign(pos=t['ra'].round(3).astype(str) + ' ' + t['dec'].round(3).astype(str)).reset_index(drop=True), idx


def offsets(ra, dec, ra0, dec0):
    """Degrees on the sky from ra0, dec0"""
    return ((ra - ra0 + 180) % 360 - 180) * np.cos(np.radians(dec0)), dec - dec0


def bot_lists(csv):
    """The lists (file names) of the fields the GitHub bot announced, or still will."""
    lg = rn.read_log()
    if 'objects' in lg:
        lg = lg[lg['objects'] == '']
    done = set(zip(lg['proposal_id'], lg['title'], lg['target'], lg['field']))
    now = dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)
    new = csv['last_release'].map(lambda t: now - dt.datetime.strptime(t, rn.TFMT) < dt.timedelta(days=rn.ANNOUNCE_DAYS))
    return set(csv[new | [k in done for k in zip(csv['proposal_id'], csv['title'], csv['target'], csv['field'])]]['tiles']) - {''}


def picture_tiles(t, ra, dec, side, visits=rn.MAX_VISITS):
    """The files for a picture of side x side tiles: around the position, at most 3 filters (that cover it about equally),
    at each tile the newest files, up to `visits`, all of the newest pipeline version there (the sky level differs between versions:
    a mix makes squares)."""
    x, y = offsets(t['ra'], t['dec'], ra, dec)
    near = t[(x.abs() < (side / 2 + 1) * STEP) & (y.abs() < (side / 2 + 1) * STEP)]
    x, y = offsets(near['ra'], near['dec'], ra, dec)
    n = near[(x.abs() < side / 2 * STEP) & (y.abs() < side / 2 * STEP)].groupby('filt')['pos'].nunique()
    if not len(n):
        return near.iloc[:0]
    near = near[near['filt'].isin(rn.rgb_filters(list(n.index[n >= 0.8 * n.max()])))]
    near = near[near['v'] == near.groupby('pos')['v'].transform('max')]
    near = near.sort_values('visit', ascending=False).groupby(['filt', 'pos']).head(visits)
    old = rn.MAX_TILES, rn.MAX_VISITS
    rn.MAX_TILES, rn.MAX_VISITS = side * side, visits
    try:
        by, _, _ = rn.choose_tiles(near, side * side, (ra, dec))
    finally:
        rn.MAX_TILES, rn.MAX_VISITS = old
    return near[near['obs_id'].isin([o for obs in by.values() for o in obs])]


def thumb_data(o, row):
    """Where a file has data, from its thumbnail (256 x 256; white: none). None without a thumbnail."""
    from PIL import Image
    for wait in (2, 10, None):
        try:
            with rn.OPENER.open(rn.file_url(o, 'thumb.png', row), timeout=60) as f:
                a = np.asarray(Image.open(io.BytesIO(f.read())).convert('RGB'))
            return ~ndimage.binary_opening((a == 255).all(2), np.ones((3, 3)))  # single white pixels are stars
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
        except OSError:
            pass
        if wait:
            time.sleep(wait)
    return None


def filling_files(p, row):
    """Of all the files at each tile and filter, those that fill it together. The newest ones may all have the same corner of the
    tile. At least MAX_VISITS, more (up to MOST_VISITS) while each adds 1% of the tile."""
    prog = p['obs_id'].str[:6]
    n = p.groupby(['filt', 'pos', prog])['obs_id'].transform('size')
    i = p.groupby(['filt', 'pos', prog]).cumcount()
    p = p[(n <= LOOK) | ((i * LOOK // n) != ((i - 1) * LOOK // n))]  # evenly over the visits
    size = p.groupby(['filt', 'pos'])['obs_id'].transform('size')
    look = p.loc[size > rn.MAX_VISITS, 'obs_id']
    with ThreadPoolExecutor(16) as ex:
        data = dict(zip(look, ex.map(lambda o: thumb_data(o, row), look)))
    keep = []
    for (f, pos), g in p.groupby(['filt', 'pos'], sort=False):
        left = {o: data[o] for o in g['obs_id'] if data.get(o) is not None}
        if len(g) <= rn.MAX_VISITS or not left:
            keep += [(o, 1 / (i + 1)) for i, o in enumerate(g['obs_id'].head(rn.MAX_VISITS))]
            continue
        full, k = np.zeros((256, 256), bool), 0
        while left and k < MOST_VISITS:
            o = max(left, key=lambda o: ((left[o] & ~full).sum(), left[o].sum()))
            adds = (left[o] & ~full).mean()
            if k >= rn.MAX_VISITS and adds < 0.01:
                break
            full |= left.pop(o)
            keep.append((o, adds))
            k += 1
        print(f'{f} {pos}: {k} of {len(g)} files, {full.mean():.0%} of the tile', flush=True)
    return p.set_index('obs_id').loc[[o for o, _ in keep]].reset_index().assign(adds=[a for _, a in keep])


def fitting_side(t, o):
    """The smallest square of tiles, 2 to 5, with all of the object's circle in it"""
    half = o['size'] / 120 * WIDER
    for side in (2, 3, 4, 5):
        p = picture_tiles(t, o['ra'], o['dec'], side)
        if len(p):
            x, y = offsets(p['ra'], p['dec'], o['ra'], o['dec'])
            if min(x.max(), y.max(), -x.min(), -y.min()) + STEP / 2 >= half:
                return side
    return 5 if half > STEP else 2  # larger than any, or at the edge of the data


def in_tiles(obj, pos):
    """Is the center of the object in a tile (or at the corner where tiles meet)?"""
    d = np.hypot(*offsets(pos[:, 0], pos[:, 1], obj['ra'], obj['dec']))
    return d.min() < STEP / 2 or (d < 0.75 * STEP).sum() > 1


def make_queue():
    import catalogs
    os.makedirs(OUT, exist_ok=True)
    t, idx = all_tiles()
    csv = rn.read_csv().astype(str)
    csv = csv[(csv['level'] == '3') & (csv['calib'] == '0')]
    every = t
    t = t[~t['file'].isin(bot_lists(csv))]
    pos = t.drop_duplicates('pos')[['ra', 'dec']].to_numpy(float)
    objs = catalogs.openngc()
    objs['size'] = pd.to_numeric(objs['size'], errors='coerce').fillna(0)
    objs = objs[~objs['otype'].isin(rn.NOT_NAMED) & objs['ids'].map(lambda x: any(i.startswith('NGC') for i in x))]
    objs = objs[[o['label'] in AGAIN or in_tiles(o, pos) for _, o in objs.iterrows()]].sort_values('size', ascending=False, kind='stable')
    rows, used = [], set()
    for i, o in objs.iterrows():
        if i in used:
            continue
        use = every if o['label'] in AGAIN else t
        side = fitting_side(use, o)
        p = picture_tiles(use, o['ra'], o['dec'], side)
        if not len(p):
            continue
        # smaller objects in the same picture share it
        at = p.drop_duplicates('pos')[['ra', 'dec']].to_numpy(float)
        rest = [j for j, b in objs.iterrows() if j != i and j not in used and b['size'] <= o['size'] and in_tiles(b, at)]
        used |= {i, *rest}
        info = idx.loc[p['file'].value_counts().index]  # the lists the files are from, the one with most files first
        days = sorted({d[:10] for d in [*info['first_release'], *info['last_release']]})
        rows.append({'name': o['label'], 'objects': ';'.join([rn.full_name(o['label']), *(rn.full_name(objs.at[j, 'label']) for j in rest)]),
                     'otype': o['otype'], 'size': o['size'], 'ra': o['ra'], 'dec': o['dec'], 'side': side,
                     'filters': ';'.join(rn.rgb_filters(p['filt'].unique())), 'proposal_id': ';'.join(dict.fromkeys(info['proposal_id'])),
                     'title': info['title'].iloc[0], 'target': info['target'].iloc[0], 'field': info['field'].iloc[0],
                     'released': f'{days[0]};{days[-1]}', 'files': len(p), 'status': 'in line'})
    q = pd.DataFrame(rows).reindex(columns=COLUMNS).fillna('').astype(str)
    old = read_queue()
    old = old[old['status'] != 'in line']
    q = pd.concat([old, q[~q['name'].isin(old['name'])]], ignore_index=True)
    q.to_csv(QUEUE, index=False)
    print(f"{len(q)} pictures, {sum(len(x.split(';')) for x in q['objects'])} objects, {q['files'].astype(int).sum()} files -> {QUEUE}")
    status()


def status():
    q = read_queue()
    made = q[q['status'] == 'made']
    there = made['image'].map(lambda f: os.path.isfile(os.path.join(OUT, f)))
    n = q['status'].value_counts()
    print(f"{there.sum()} made and waiting to be posted, {n.get('in line', 0)} in line to be made, {n.get('posted', 0)} posted, "
          f"{n.get('failed', 0)} failed, {(~there).sum()} removed by you, {len(q)} in all", flush=True)
    for _, r in q[q['status'].isin(['failed', 'posting'])].iterrows():
        print(f"  {r['status']}: {r['name']} {r['note']}")


# ---------- pictures ----------
def released(r):
    """'released 9-10 Nov 2026'"""
    a, b = [dt.date.fromisoformat(d) for d in r['released'].split(';')]
    first = '' if a == b else f'{a.day}-' if (a.year, a.month) == (b.year, b.month) else f'{a.day} {a:%b} - ' if a.year == b.year else f'{a.day} {a:%b %Y} - '
    return f'released {first}{b.day} {b:%b %Y}'


def fill_small(img, *args, _fill=cl.fill_gaps, **kw):
    """Color Lab's fill_gaps, but gaps of more than HOLE pixels stay empty: filled, they become streaks of false light."""
    lab, n = ndimage.label(np.isnan(img))
    big = np.bincount(lab.ravel(), minlength=n + 1) > HOLE
    big[0] = False
    out, holes, it = _fill(img, *args, **kw)
    out[big[lab]] = np.nan
    return out, holes, it


def file_position(o, row):
    """RA, Dec of a file's center, from the file itself: our lists can be older than STScI's last reprocessing."""
    for size in (250_000, 2_000_000, 8_000_000):  # the more exposures, the longer
        head = rn._get(rn.file_url(o, 'coadd.asdf', row), 0, size - 1).decode('latin1')
        i = head.rfind('\n    wcsinfo:')
        m = [re.search(rf'\n      {k}: ([-\d.eE+]+)', head[i:]) for k in ('ra', 'dec')] if i > 0 else [None]
        if all(m):
            return float(m[0][1]), float(m[1][1])
    raise ValueError(f'no position in {o}')


def fetch_parts(o, row, folder):
    """The parts of a file that roman_plot.py needs (tree, data, weight, context), at their places in a file of the full size; the
    other arrays are holes. A third of the download."""
    url, out, piece = rn.file_url(o, 'coadd.asdf', row), os.path.join(folder, f'{o}_coadd.asdf'), 16 << 20
    if os.path.isfile(out):  # whole: from a run that was stopped
        return
    with rn._open_range(url, 0, 0) as f:
        size = int(f.headers['Content-Range'].split('/')[-1])
    tail = rn._get(url, size - 65536, size - 1)
    offs = [int(x) for x in re.findall(rb'^- (\d+)', tail[tail.rfind(b'#ASDF BLOCK INDEX'):], re.M)]
    head, ends = rn._get(url, 0, offs[0] - 1), offs[1:] + [size - len(tail)]
    with open(out + '.part', 'wb') as f:
        f.truncate(size)
        f.write(head)
        for k in (b'data', b'weight', b'context'):
            i = int(re.search(rb'\n  %s: !core/ndarray-[\d.]+\s*\n    source: (\d+)' % k, head)[1])
            for a in range(offs[i], ends[i], piece):
                b = rn._get(url, a, min(a + piece, ends[i]) - 1)
                if a == offs[i] and b[:4] != b'\xd3BLK':
                    raise IOError(f'{o} {k}: bad block')
                f.seek(a)
                f.write(b)
        f.seek(size - len(tail))
        f.write(tail)
        f.flush()
        os.fsync(f.fileno())
    os.replace(out + '.part', out)


def known(names):
    """The objects of a picture (full names) -> [(label, ra, dec, size in arcmin)]"""
    import catalogs
    c = catalogs.openngc().set_index('label')
    return [(n, *(float(c.at[n, k] or 0) for k in ('ra', 'dec', 'size'))) for n in (x.split(' (')[0] for x in names)]


def circles(rgb, marks):
    """A small copy with a circle for each object. marks: (label, x, y, radius) in pixels of rgb, y down -> PIL image"""
    from PIL import Image, ImageDraw, ImageFont
    from matplotlib import font_manager
    k = CIRCLE_SIDE / max(rgb.shape[:2])
    im = Image.fromarray(np.ascontiguousarray(rgb)).resize((round(rgb.shape[1] * k), round(rgb.shape[0] * k)), Image.LANCZOS)
    d, font = ImageDraw.Draw(im), ImageFont.truetype(font_manager.findfont('DejaVu Sans'), 24)
    for label, x, y, rad in marks:
        x, y, rad = x * k, y * k, max(rad * k, 8)
        for w, color in ((5, 'black'), (2, 'cyan')):
            d.ellipse([x - rad - w // 2, y - rad - w // 2, x + rad + w // 2, y + rad + w // 2], outline=color, width=w)
        a, b, c, e = d.textbbox((0, 0), label, font=font, stroke_width=2)
        # above the circle, below it, or (the circle is larger than the picture) at the center
        ty = next((q for q in (y - rad - 34, y + rad + 6) if 4 < q < im.height - 34), y - 12)
        d.text((min(max(x - (c - a) / 2, 4), im.width - (c - a) - 6), min(max(ty, 4), im.height - 34)), label, font=font, fill='cyan', stroke_width=2, stroke_fill='black')
    return im


def finished(folder, f, match, obs):
    """Is there a mosaic of just these files, from a run that was stopped"""
    path = os.path.join(folder, f"roman_{f}{'_detgrad' if match == 'gradient' else ''}.pkl")
    if not os.path.isfile(path):
        return False
    try:
        with open(path, 'rb') as g:
            old = pickle.load(g)['key']['files']
    except Exception:  # cut when the computer stopped
        os.remove(path)
        return False
    return {x[0] for x in old} == {f'{o}_coadd.asdf' for o in obs}


def clean_image(p, row, folder, match, objs):
    """The picture by roman_plot.py, small holes filled. match='gradient': a brightness pattern taken off each detector, for the
    faint light of galaxies and nebulae; True: a plane. -> rgb (north up), filters, arcsec per pixel, marks for circles()"""
    import roman_plot as rp
    from astropy.io import fits
    from astropy.wcs import WCS
    filts = sorted(p['filt'].unique())
    for f in filts:  # one filter at a time in memory; its mosaic is kept in a pkl until the picture is made
        obs, t0 = list(p.loc[p['filt'] == f, 'obs_id']), time.time()
        if not finished(folder, f, match, obs):
            with ThreadPoolExecutor(6) as ex:
                list(ex.map(lambda o: fetch_parts(o, row, folder), obs))
            t1 = time.time()
            rp.load(folder, f, gradient=match == 'gradient')
            print(f'{f}: {len(obs)} files, download {(t1 - t0) / 60:.1f} min, mosaic {(time.time() - t1) / 60:.1f} min', flush=True)
        for o in obs:
            if os.path.isfile(os.path.join(folder, f'{o}_coadd.asdf')):
                os.remove(os.path.join(folder, f'{o}_coadd.asdf'))
    rgb = rp.roman_plot(folder, filts, match=match, fill=True, cmap='gray', png=False)[::-1]
    ms = [rp.load(folder, f, gradient=match == 'gradient') for f in filts]
    at = rp.same_grid(ms)[0]
    x, y = WCS(fits.Header.fromstring(ms[0]['header'])).wcs_world2pix([o[1] for o in objs], [o[2] for o in objs], 0)
    scale = rn.PIXEL * ms[0]['block']
    marks = [(o[0], i - at[1].start, rgb.shape[0] - 1 - (j - at[0].start), o[3] * 30 / scale) for o, i, j in zip(objs, x, y)]
    return rgb, filts[::-1], scale, marks


def covered(rgb, marks):
    """How much of each object's circle has data in the picture -> {label: 0 to 1}"""
    data = ndimage.maximum_filter(rgb.max(2), 9) > 0  # the sky may be black, but not without any light around
    y, x = np.ogrid[:rgb.shape[0], :rgb.shape[1]]
    out = {}
    for label, cx, cy, rad in marks:
        c = max(int(np.pi * max(rad, 8) ** 2), 1)  # the whole circle, also what is outside the picture
        out[label] = float((data & ((x - cx) ** 2 + (y - cy) ** 2 < max(rad, 8) ** 2)).sum() / c)
    return out


def bot_image(row, p, side, at, objs):
    """The bot's mosaic, without labels -> as clean_image"""
    import hst_bot as hb
    kept = {}

    def named(*_):
        return pd.DataFrame({'oid': range(len(objs)), 'label': [o[0] for o in objs], 'rank': 0, 'ra': [o[1] for o in objs],
                             'dec': [o[2] for o in objs], 'otype': '', 'ids': [set() for _ in objs]})

    def draw(img, labels):
        kept.update(labels=labels, height=img.shape[0])
        return img

    def frame(ref, labels):  # also those in a gap of the data
        x, y = cl.grid(ref)[1].world_to_pixel_values(labels['ra'].to_numpy(float), labels['dec'].to_numpy(float))
        return labels.assign(x=x, y=y)
    old = hb.named_objects, hb.select_labels, hb.draw_labels, hb.frame_labels
    hb.named_objects, hb.select_labels, hb.draw_labels, hb.frame_labels = named, lambda labels, _: labels, draw, frame
    visits, rn.MAX_VISITS, rn.MAX_TILES = rn.MAX_VISITS, MOST_VISITS, side * side
    try:
        img, filts, _, scale, _, _ = rn.color_image(row, p[['obs_id', 'ra', 'dec']], at)
    finally:
        hb.named_objects, hb.select_labels, hb.draw_labels, hb.frame_labels = old
        rn.MAX_VISITS = visits
    size = {o[0]: o[3] for o in objs}
    marks = [(q['label'], q['x'], kept['height'] - 1 - q['y'], size[q['label']] * 30 / scale) for _, q in kept['labels'].iterrows()] if kept else []
    return img, filts, scale, marks


def post_text(r, csv=None):
    """The text of a post from its row in the queue (with filters)"""
    csv = rn.read_csv().astype(str) if csv is None else csv
    names, filts, progs = r['objects'].split(';'), r['filters'].split(';'), r['proposal_id'].split(';')
    pis = [next((x for x in csv.loc[csv['proposal_id'] == i, 'pi'] if x.strip() and x != 'nan'), '') for i in progs]  # MAST does not tell all
    prog = '; '.join(f"{i}, PI {pi}" if pi else i for i, pi in zip(progs, pis))
    if r['fix_of']:
        text = rn.with_names(lambda some: f"\U0001F916 A fuller #Roman picture of {some or names[0]}: the first one missed visits that cover its black areas.\n"
                             f"{float(r['ra']):.3f} {float(r['dec']):+.3f}\n{'RGB filters' if len(filts) > 1 else 'Filter'}: {', '.join(filts)}. {rn.CREDIT}", names)
        return text
    text = rn.with_names(lambda some: f"\U0001F916 {'Again, now whole. ' if names[0] in AGAIN else ''}From the #Roman archive, not new data ({released(r)}): "
                         f"{some or names[0]}\n{float(r['ra']):.3f} {float(r['dec']):+.3f}\n{'RGB filters' if len(filts) > 1 else 'Filter'}: {', '.join(filts)}. "
                         f"Program{'s' if len(progs) > 1 else ''} {prog}. {rn.CREDIT}", names)
    if not text.endswith(rn.CREDIT) or len(text) > rn.BSKY_LIMIT:
        raise ValueError(f'the text is too long, the credit would be cut: {text}')
    return text


def make(r, t, csv):
    """One picture of the queue -> jpg in OUT and its row. t: all_tiles()."""
    import hst_bot as hb
    import roman_plot as rp
    t0, name, side = time.time(), r['name'], int(r['side'])
    ra, dec = float(r['ra']), float(r['dec'])
    p = picture_tiles(t, ra, dec, side, 10 ** 6)
    lists = csv[csv['tiles'].isin(p['file'])]
    # which files are only on MAST: by visit, as file_url() wants it
    mast = set(p.loc[p['file'].isin(lists.loc[lists['base'] != '', 'tiles']), 'visit']) | {v for m in lists['mast_visits'] for v in m.split(';') if v}
    row = {'proposal_id': r['proposal_id'], 'title': r['title'], 'field': r['field'], 'base': '', 'mast_visits': ';'.join(mast), 'ra': ra, 'dec': dec}
    p = filling_files(p, row)
    with ThreadPoolExecutor(8) as ex:
        at = list(ex.map(lambda o: file_position(o, row), p['obs_id']))
    off = np.hypot(*offsets(np.array([a[0] for a in at]), np.array([a[1] for a in at]), p['ra'].to_numpy(float), p['dec'].to_numpy(float)))
    note = f'{(off > 0.01).sum()} files left out: not where the list says' if (off > 0.01).any() else ''
    p = p[off <= 0.01]
    rn.OUT = os.path.join(TMP, re.sub(r'\W+', '_', name))
    os.makedirs(rn.OUT, exist_ok=True)
    cl.fill_gaps = fill_small
    image, names = re.sub(r'\W+', '_', name) + '.jpg', r['objects'].split(';')
    objs = known(names)
    region = p['obs_id'].map(lambda o: rn.cell_of(o)[1])
    if (region == region.mode()[0]).mean() > 0.95:
        match = True if r['otype'] in CLUSTERS and name not in NEBULOUS else 'gradient'
        p = p[region == region.mode()[0]]
        p = p[p.groupby('filt')['adds'].rank(method='first', ascending=False) <= MOST_FILES]  # those that fill most
        try:
            rgb, filts, scale, marks = clean_image(p, row, rn.OUT, match, objs)
        except rp.GradientError as e:  # all the filters again, the same way
            note = f'{note}; no gradients by detector ({e}), planes'.strip('; ')
            shutil.rmtree(rn.OUT)
            os.makedirs(rn.OUT)
            rgb, filts, scale, marks = clean_image(p, row, rn.OUT, True, objs)
    else:  # roman_plot.py makes one projection region at a time, the bot's mosaic joins them
        rgb, filts, scale, marks = bot_image(row, p, side, (ra, dec), objs)
        note = (note + "; the bot's method: two projection regions").strip('; ')
    tiles = p.groupby('filt')['pos'].nunique().max()
    seen = covered(rgb, marks)
    print('of each circle with data:', {k: round(v, 2) for k, v in seen.items()}, flush=True)
    hidden = seen.get(name, 0) < SEEN and float(r['size']) < side * STEP * 60  # larger than the picture: always in part
    if hidden:
        note = (note + f'; only {seen.get(name, 0):.0%} of it is in the data').strip('; ')
    else:  # neighbours without data are not named
        names = [n for n in names if n.split(' (')[0] == name or seen.get(n.split(' (')[0], 0) >= SEEN]
        r = {**r, 'objects': ';'.join(names)}
        marks = [m for m in marks if m[0] == name or seen[m[0]] >= SEEN]
    small, jpg = rp.bsky_jpg(rgb[::-1])
    h, w = small.shape[:2]
    scale *= rgb.shape[1] / w
    with open(os.path.join(OUT, image), 'wb') as f:
        f.write(jpg)
    circles(rgb, marks).save(os.path.join(OUT, image[:-4] + '_circle.jpg'), quality=92)
    color = len(filts) > 1
    text = post_text({**r, 'filters': ';'.join(filts)}, csv)
    alt = f"Roman {'color' if color else 'greyscale'} mosaic of {', '.join(names)}, {'filters' if color else 'filter'} {', '.join(filts)}, from archive data " \
          f"{released(r)}, program {r['proposal_id'].replace(';', ', ')} ({r['title']}). Automatic processing."
    os.sync()
    shutil.rmtree(rn.OUT, ignore_errors=True)  # only now: a run that stopped goes on from what is there
    update(name, status='held' if hidden or r['fix_of'] else 'made', objects=r['objects'], image=image, width=w, height=h, text=text, alt=alt, tiles=tiles, files=len(p), filters=';'.join(filts),
           made=dt.datetime.now().strftime(rn.TFMT), minutes=round((time.time() - t0) / 60, 1), note=note)


def alone(what):
    """One run of a kind at a time -> the lock, to be kept"""
    if not os.path.ismount(rn.PNY) or not os.path.isfile(QUEUE):
        raise SystemExit('PNY is not there')  # the service tries again later
    f = open(os.path.join(OUT, f'{what}.lock'), 'w')
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit(f'another run does this already ({what})')
    return f


def online():
    for url in (rn.S3, 'https://huggingface.co'):
        try:
            urllib.request.urlopen(urllib.request.Request(url, method='HEAD'), timeout=30).close()
        except urllib.error.HTTPError:
            pass  # an answer
        except Exception:
            return False
    return True


def make_pictures(only=None, most=None):
    """Make what is in line, then once more what failed; after a stop, from the same picture and the files it already has"""
    lock, n = alone('make'), 0  # noqa: F841
    only = list(only or [])
    again = bool(only)
    t = None
    while most is None or n < most:
        q = read_queue()
        tries = pd.to_numeric(q['tries'], errors='coerce').fillna(0)
        if again:
            todo = q[(q['name'] == only.pop(0)) & ~q['status'].isin(['posted', 'posting'])] if only else q.iloc[:0]
            if not len(todo) and only:
                continue
        else:
            ok = tries < TRIES
            todo = pd.concat([q[ok & (q['status'] == s)].sort_values('tries', ascending=False, kind='stable') for s in ('in line', 'failed')])
            for name in q.loc[~ok & (q['status'] == 'in line'), 'name']:
                update(name, status='failed', note=f'stopped {TRIES} times')
        if not len(todo):
            break
        r, n = todo.iloc[0], n + 1
        while not online():
            print('no network, waiting', flush=True)
            time.sleep(120)
        k = int(tries[r.name]) if not again else 0
        if k == TRIES - 1:  # the last time: from the beginning
            shutil.rmtree(os.path.join(TMP, re.sub(r'\W+', '_', r['name'])), ignore_errors=True)
        update(r['name'], tries=k + 1)
        print(f"{dt.datetime.now():{rn.TFMT}} {r['name']}, start {k + 1}", flush=True)
        try:
            if t is None:
                t, csv = all_tiles()[0], rn.read_csv().astype(str)
            make(r, t, csv)
        except Exception as e:
            if not os.path.ismount(rn.PNY):
                raise
            print(f"{r['name']} failed: {e!r}", flush=True)
            if online():
                update(r['name'], status='failed', note=f'{type(e).__name__}: {e}'[:200])
            else:  # not the picture's fault
                update(r['name'], tries=k)
                only = [r['name'], *only] if again else only
        status()


# ---------- posts ----------
def reply_to(client, url):
    """The reference for a reply under a post, which may be a reply itself"""
    from atproto import models
    p = client.get_posts([f"at://{client.me.did}/app.bsky.feed.post/{url.split('/')[-1]}"]).posts[0]
    ref = models.ComAtprotoRepoStrongRef.Main(uri=p.uri, cid=p.cid)
    return models.AppBskyFeedPost.ReplyRef(root=p.record.reply.root if p.record.reply else ref, parent=ref)


def reply_circles(client, r, url):
    """The small picture with the circles, as a reply under the post (url) -> its url, '' without the picture"""
    from atproto import models
    path = os.path.join(OUT, r['image'][:-4] + '_circle.jpg')
    if not os.path.isfile(path):
        return ''
    from PIL import Image
    objs = known(r['objects'].split(';'))
    sizes = ', '.join(f'{o[0]} {o[3]:g}′' for o in objs)
    text = f"{'Circles' if len(objs) > 1 else 'Circle'}: position and size in the OpenNGC catalog ({sizes})."
    with Image.open(path) as im:
        size = models.AppBskyEmbedDefs.AspectRatio(width=im.width, height=im.height)
    with open(path, 'rb') as f:
        a = client.send_image(text=text, image=f.read(), image_alt=f'The same picture, smaller, with {sizes} marked by circles.', image_aspect_ratio=size,
                              reply_to=reply_to(client, url))
    return f"https://bsky.app/profile/{client.me.handle}/post/{a.uri.split('/')[-1]}"


def fix_reply(client, r, text, data, size):
    """The better picture, as a reply under the faulty post -> its url"""
    from atproto import models
    a = client.send_image(text=rn.builder(text), image=data, image_alt=r['alt'], image_aspect_ratio=models.AppBskyEmbedDefs.AspectRatio(width=size[0], height=size[1]),
                          reply_to=reply_to(client, r['fix_of']))
    return f"https://bsky.app/profile/{client.me.handle}/post/{a.uri.split('/')[-1]}"


def git(*args, **kw):
    return subprocess.run(['git', '-C', rn.HERE, *args], check=True, capture_output=True, timeout=300, **kw).stdout


def push_list():
    """The posts of the queue that are not in the bot's list on GitHub, or without their reply there, go into it. The commit is made
    on what GitHub has, without touching the files, the branch or the commits of this folder."""
    q = read_queue()
    q = q[q['status'] == 'posted']
    path = os.path.relpath(rn.LOG, rn.HERE)
    for wait in (5, 30, None):  # the GitHub bot may push at the same time
        git('fetch', '-q', REMOTE, 'main')
        base = git('rev-parse', 'FETCH_HEAD').decode().strip()
        lg = pd.read_csv(io.BytesIO(git('show', f'{base}:{path}')), dtype=str, keep_default_na=False).reindex(columns=rn.LOG_COLUMNS, fill_value='')
        new = []
        for _, r in q.iterrows():
            reply = r['reply'] if r['reply'].startswith('http') else ''
            if (lg['mosaic'] == r['post']).any():
                if reply and (lg.loc[lg['mosaic'] == r['post'], 'reply'] != reply).any():
                    lg.loc[lg['mosaic'] == r['post'], 'reply'] = reply
                    new.append(r['name'])
                continue
            rec = {'proposal_id': r['proposal_id'], 'title': r['title'], 'target': r['target'], 'field': r['field'],
                   'release': r['released'].split(';')[-1], 'mosaic': r['post'], 'reply': reply, 'objects': r['objects']}
            lg = pd.concat([lg, pd.DataFrame([rec])], ignore_index=True).fillna('')
            new.append(r['name'])
        if not new:
            return
        blob = git('hash-object', '-w', '--stdin', input=lg.to_csv(index=False).encode()).decode().strip()
        index = os.path.join(OUT, 'git_index')
        env = {**os.environ, 'GIT_INDEX_FILE': index}
        git('read-tree', base, env=env)
        git('update-index', '--cacheinfo', f'100644,{blob},{path}', env=env)
        tree = git('write-tree', env=env).decode().strip()
        os.remove(index)
        commit = git('commit-tree', tree, '-p', base, '-m', f"Roman archive post: {', '.join(new)}").decode().strip()
        try:
            git('push', '-q', REMOTE, f'{commit}:refs/heads/main')
            print(f"list pushed: {', '.join(new)}", flush=True)
            return
        except subprocess.CalledProcessError:
            if wait is None:
                raise
            time.sleep(wait)


def records(client):
    """The account's last 100 posts, from its own store (not the feed, which may be late) -> [(url, uri, record)]"""
    r = client.com.atproto.repo.list_records({'repo': client.me.did, 'collection': 'app.bsky.feed.post', 'limit': 100})
    return [(f"https://bsky.app/profile/{client.me.handle}/post/{x.uri.split('/')[-1]}", x.uri, x.value) for x in r.records]


def settle(login):
    """What a stop left open: a post that may be out (looked up on Bluesky, never posted twice), replies, the list. login() -> client"""
    q = read_queue()
    for _, r in q[q['status'] == 'posting'].iterrows():
        url = next((u for u, _, x in records(login()) if x.text == r['text']
                    and (x.reply.parent.uri if x.reply else '').split('/')[-1] == r['fix_of'].split('/')[-1]), '')
        print(f"{r['name']}: {'was posted, ' + url if url else 'was not posted'}", flush=True)
        if url:
            update(r['name'], status='posted', post=url)
        else:
            update(r['name'], status='made' if int(r['post_tries'] or 0) < TRIES else 'not posted', posted=r['posted'] if r['fix_of'] else '')
    q = read_queue()
    for _, r in q[(q['status'] == 'posted') & ((q['reply'] == '') | q['reply'].str.startswith('failed'))].iterrows():
        if r['reply'].count('failed') >= TRIES:
            continue
        key = r['post'].split('/')[-1]
        url = next((u for u, _, x in records(login()) if x.reply and x.reply.parent.uri.split('/')[-1] == key and x.text.startswith('Circle')), '')
        try:
            url = url or reply_circles(login(), r, r['post']) or 'none'
        except Exception as e:
            url = f"{r['reply']} failed: {e!r}"[:60 * TRIES].strip()
            print(f"{r['name']} reply: {e!r}", flush=True)
        update(r['name'], reply=url)
    push_list()


def post_next(login, fixes=False):
    """Post the next picture that is made (fixes: the next one that goes under a faulty post), with its reply and its row in the
    bot's list. -> False when there is none"""
    settle(login)
    q = read_queue()
    q = q[(q['status'] == 'made') & ((q['fix_of'] != '') == fixes) & q['image'].map(lambda f: os.path.isfile(os.path.join(OUT, f)))]
    if not len(q):
        return False
    r = q.iloc[0]
    text, client = post_text(r), login()
    with open(os.path.join(OUT, r['image']), 'rb') as f:
        data = f.read()
    update(r['name'], status='posting', text=text, posted=r['posted'] if fixes else dt.datetime.now().strftime(rn.TFMT), post_tries=int(r['post_tries'] or 0) + 1)
    size = int(r['width']), int(r['height'])
    url = fix_reply(client, r, text, data, size) if fixes else rn.post(client, text, data, r['alt'], size)
    update(r['name'], status='posted', post=url)
    print(f"{r['name']}: {url}", flush=True)
    settle(login)
    status()
    return True


def post_all(every):
    """A post every so many hours, counted from the last one also after a stop, until all pictures are made and posted"""
    lock = alone('post')  # noqa: F841
    while True:
        kept = []

        def login():
            if not kept:
                kept.append(rn.bsky())
            return kept[0]
        try:
            settle(login)
            while post_next(login, fixes=True):  # not counted in the hours
                pass
            q = read_queue()
            tries = pd.to_numeric(q['tries'], errors='coerce').fillna(0)
            last = pd.to_datetime(q['posted'], errors='coerce').max()
            if pd.isna(last) or dt.datetime.now() - last >= dt.timedelta(hours=every):
                if not post_next(login) and not ((q['status'] == 'in line') | ((q['status'] == 'failed') & (tries < TRIES))).any():
                    print('all are posted')
                    return
        except Exception as e:
            if not os.path.ismount(rn.PNY):
                raise
            out = getattr(e, 'stderr', None)
            print(f"{dt.datetime.now():{rn.TFMT}} trying again in 10 minutes: {e!r} {out.decode()[-300:] if out else ''}", flush=True)
        time.sleep(600)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('do', choices=['queue', 'make', 'status', 'post'])
    ap.add_argument('--only', nargs='+', help='make: these pictures (by their first object), also when they are already made')
    ap.add_argument('-n', type=int, help='make: at most this many')
    ap.add_argument('--every', type=float, help='post: go on, one every so many hours')
    a = ap.parse_args()
    if a.do == 'queue':
        make_queue()
    elif a.do == 'make':
        make_pictures(a.only, a.n)
    elif a.do == 'status':
        status()
    else:
        if a.every:
            post_all(a.every)
        else:
            lock = alone('post')  # noqa: F841
            client = rn.bsky()
            post_next(lambda: client)


if __name__ == '__main__':
    main()
