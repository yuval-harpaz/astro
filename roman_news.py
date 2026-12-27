"""Roman (WFI) news: docs/roman_latest.csv for docs/roman_latest_release.html, and the astrobotroman Bluesky bot.

Runs in .github/workflows/roman_news.yml every 3 hours.

CSV: MAST's Roman search, level 3 (coadds on fixed 4.6' sky tiles, "skycells", north-aligned, thousands of s;
level 2 single exposures are no longer listed, 2026-12-11; the level-2 code paths stay for old lists) observed in the last
KEEP_DAYS, rebuilt each run and merged with the earlier cards, which never age out: one row per program / title /
target / field / level; tile lists: Hugging Face dataset HF_REPO
of each science level-3 card (the page's tile grid and downloads). docs/roman_state.json: previews downloadable.

Bot (needs BWORD_ROMAN; handle BNDL_ROMAN or astrobotroman.bsky.social), for new non-calibration programs with
level-3 data, once MAST serves the files:
  1. an announcement with the preview of the middle tile,
  2. a separate post: a color mosaic stitched from the level-3 coadds. Only the 'data' array of each coadd is fetched
     (HTTP ranges: ~1/5 of the file), block-averaged at once and pasted by its pixel offset on the shared skycell grid
     (no reprojection), at most MAX_TILES tiles per filter and MAX_SIDE pixels; nothing large is kept or committed,
  3. a reply under the mosaic when the files are only on MAST so far (Color Lab cannot read them).
Log: docs/bot_roman_posts.csv.

Options: --since ISO (query from then instead of the last KEEP_DAYS: backfills cards, tile lists and index), --dry (csv only: no posts, no state change),
--mosaic KEY (make the mosaic of one row, "proposal_id|field|title", e.g. "1060|052m38|CAR 169.2: ...", locally, no post), --no-bot.
"""
import argparse
import datetime as dt
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request
import warnings

import numpy as np
import pandas as pd
from astropy.time import Time

HERE = os.path.dirname(os.path.abspath(__file__))
CSV = os.path.join(HERE, 'docs', 'roman_latest.csv')
STATE = os.path.join(HERE, 'docs', 'roman_state.json')
LOG = os.path.join(HERE, 'docs', 'bot_roman_posts.csv')
HF_REPO = 'yuvharpaz/roman-tiles'  # Hugging Face dataset: tile lists of science level-3 cards (tile_lists)
HF_URL = f'https://huggingface.co/datasets/{HF_REPO}/resolve/main/'
PNY = '/media/yuval/PNY'  # local data drive; GitHub runs use data/tmp
OUT = os.environ.get('ROMAN_OUT') or (os.path.join(PNY, 'Roman', 'roman_bot') if os.path.isdir(PNY)
                                      else os.path.join(HERE, 'data', 'tmp', 'roman_bot'))
PAGE_URL = 'https://yuval-harpaz.github.io/astro/roman_latest_release.html'
LAB_URL = 'https://yuval-harpaz.github.io/astro/color_lab.html'
MAST = 'https://mast.stsci.edu/search/roman/api/v0.1/search'  # MAST's Roman search; the older catalog (CAOM) got no level 3 after 2026-12-02
PAGE = 5000  # rows per request
S3 = os.environ.get('ROMAN_S3', 'https://stpubdata.s3.amazonaws.com/roman/public/')  # {program}/L2 or L3/{name}_{suffix}
MAST_FILE = 'https://mast.stsci.edu/api/v0.1/Download/file?uri=mast:ROMAN/product/'  # {name}_{suffix}: programs not on S3 (yet)
HANDLE = 'astrobotroman.bsky.social'
CREDIT = 'Credit: NASA, STScI.'
KEEP_DAYS = 14  # each run asks MAST for observations this recent (tiles come ~4 days later); cards stay on the page for good
ANNOUNCE_DAYS = 10  # announce programs with level-3 data observed this recently (tiles come ~4 days later)
MAX_POSTS = 1  # announcements per run (every 3 hours), each followed by its mosaic post; newest first, the others wait for the next runs
THUMBS = 8
MAX_TILES = int(os.environ.get('ROMAN_MAX_TILES', 25))  # per filter, nearest the center
MAX_MAST_FILES = 27  # a mosaic on GitHub, files only on MAST: after ~20 (2 GB) MAST gets very slow there, 4 minutes a file
MAX_SIDE = 3000  # mosaic pixels
LEDA_MIN = 0.5  # arcmin: a mosaic is centered on a LEDA galaxy from this size, when the field has no NGC / IC object of 1' or more
MOSAIC_MINUTES = 45  # a mosaic slower than this is given up (GitHub stops the whole job after 120)
MAX_VISITS = 3  # visits of a tile position averaged in a mosaic
PIXEL = 0.055  # arcsec, of the coadds
FIELD_DEG = 2.0  # level 2 joins a level-3 field of its program this close
FIELD_LINK = 1.0  # degrees: level-3 projection regions of a program this close are one field
FIELD_TOUCH = 0.2  # degrees: level-3 projection regions of a program with tiles this close (~3 tiles) are one field
TILE_STEP = 4800  # skycell spacing on the projection grid (5000-pixel cells, 200-pixel overlap)
BSKY_LIMIT = 300
CALIB = ['dark', 'cooldown', 'monitor', 'ghost', 'defocus', 'focus', 'prism', 'grism', 'straylight', 'stray light',
         'background', 'flat', 'alignment', 'attenuation', 'ice charac', 'spectrophotometric', 'persistence',
         'maintenance', 'standards', 'stability', 'rcs', 'mpa', 'checkout', 'calibration', 'linearity', 'bias']
COLUMNS = ['proposal_id', 'title', 'target', 'field', 'pi', 'level', 'calib', 'files', 'filters', 'exptime_min', 'exptime_max',
           'first_release', 'last_release', 'observed_min', 'observed_max', 'ra', 'dec', 'middle', 'thumbs', 'previews', 'tiles',
           'radius', 'positions', 'base', 'mast_visits', 'objects']  # radius: degrees around ra, dec that the files cover (the page's search by position);
# positions: level 3, distinct tile positions (a file per filter, visit and pipeline version at each), from the tile list;
# base: where the page gets the files when the public S3 copy lacks the program (MAST_FILE; no CORS there: images and
# downloads only), empty for S3; mast_visits: visits of the card (v09001001001001;...) that S3 lacks so far, same consequences;
# objects: the largest named objects in the tiles, for the card's title (NGC 1316 (Fornax A);NGC 1317)
KEY = ['proposal_id', 'title', 'target', 'field', 'level']
LOG_COLUMNS = ['proposal_id', 'title', 'target', 'field', 'release', 'announce', 'mosaic', 'reply', 'objects']  # objects: only for roman_ngc.py's posts of older data
TFMT = '%Y-%m-%d %H:%M'


def log(msg):
    print(f'{dt.datetime.now(dt.timezone.utc):%H:%M:%S}  {msg}', flush=True)


# ---------- MAST ----------
SEARCH_COLS = ['fileSetName', 'program', 'program_title', 'investigator_name', 'optical_element', 'exposure_time', 'exposure_start_time',
               'ra', 'dec', 'calibration_software_version', 'access', 's_region']


def search(conditions, offset=0):
    """One page of MAST's Roman search -> (rows, total). It is slow (up to ~1 minute a page) and fails now and then: retry."""
    body = {'select_cols': SEARCH_COLS, 'conditions': conditions, 'limit': PAGE, 'offset': offset,
            'sort_by': ['fileSetName'], 'sort_desc': [False]}
    for wait in (20, 60, 180, None):
        try:
            req = urllib.request.Request(MAST, json.dumps(body).encode(), {'Content-Type': 'application/json'})
            with urllib.request.urlopen(req, timeout=300) as r:
                if r.status == 204:  # nothing found
                    return [], 0
                j = json.load(r)
            return j['results'], int(j['totalResults'])
        except Exception as e:
            if wait is None:
                raise
            log(f'MAST request failed ({type(e).__name__}: {str(e)[:150]}), retry in {wait} s')
            time.sleep(wait)


def search_all(conditions):
    """All rows of a search, page by page (sorted by name, so the pages do not overlap)."""
    rows, n = search(conditions)
    while len(rows) < n:
        more, _ = search(conditions, len(rows))
        if not more:
            raise RuntimeError(f'MAST: {len(rows)} of {n} rows')
        rows += more
    return rows


def query(since_mjd):
    """Level-3 tiles (skycells) of exposures taken since since_mjd. Roman data are public at once, so the observation time
    stands for the release time (the file dates change whenever STScI reprocesses a tile). A request per day, 4 at a time."""
    from concurrent.futures import ThreadPoolExecutor
    days = [Time(d, format='mjd').iso[:10] for d in range(int(since_mjd), int(Time.now().mjd) + 2)]
    with ThreadPoolExecutor(4) as ex:
        parts = list(ex.map(lambda ab: search_all([{'dataset_category': 'skycell'}, {'exposure_start_time': f'{ab[0]}..{ab[1]}'}]),
                            zip(days[:-1], days[1:])))
    d = pd.DataFrame([r for p in parts for r in p])
    log(f'level 3: {len(d)} rows observed since {days[0]}')
    if not len(d):
        return d
    d = d[d['access'].fillna('PUBLIC') == 'PUBLIC'].drop_duplicates('fileSetName')
    spec = d['optical_element'].map(is_spectrum) | d['fileSetName'].map(is_spectrum)
    if spec.any():
        log(f'{spec.sum()} spectra (GRISM / PRISM) skipped')
    d = d[~spec & d['fileSetName'].map(cell_of).notna()]
    t = Time([str(x)[:23] for x in d['exposure_start_time']], format='isot').mjd if len(d) else []
    text = lambda c, empty='': d[c].fillna(empty).astype(str).values
    # this search has no target name: 'FIELD', as MAST's older catalog has for every survey program
    return pd.DataFrame({'obs_id': d['fileSetName'].values, 'proposal_id': d['program'].astype(int).astype(str).values,
                         'proposal_pi': text('investigator_name'), 'obs_title': text('program_title', 'untitled in MAST'),
                         'target_name': 'FIELD', 'filters': text('optical_element'),
                         't_exptime': d['exposure_time'].astype(float).values, 't_obs_release': t, 't_min': t,
                         's_region': text('s_region'), 'v': text('calibration_software_version'), 'level': 3})


NOT_NAMED = ('*', '**', 'As*', '?')  # OpenNGC entries that are stars, or nothing


def card_objects(ra, dec, n=3, smallest=1):
    """The n largest named objects (OpenNGC, from `smallest` arcmin) in level-3 tiles with these centers, with common names,
    joined by ';'. In: the center is in a tile, or a tile is well inside the object. The page does the same per tile."""
    sys.path.insert(0, HERE)
    import catalogs
    c = np.unique(np.round(np.c_[np.asarray(ra, float), np.asarray(dec, float)], 3), axis=0)
    c = np.radians(c[np.isfinite(c).all(1)])
    if not len(c):
        return ''
    xyz = lambda a, d: np.c_[np.cos(d) * np.cos(a), np.cos(d) * np.sin(a), np.sin(d)]
    df = catalogs.openngc()
    df = df.assign(size=pd.to_numeric(df['size'], errors='coerce'))
    df = df[(df['size'] >= smallest) & ~df['otype'].isin(NOT_NAMED)]
    cos = (xyz(np.radians(df['ra'].to_numpy(float)), np.radians(df['dec'].to_numpy(float))) @ xyz(c[:, 0], c[:, 1]).T).max(1)
    sep = np.degrees(np.arccos(np.clip(cos, -1, 1)))
    df = df[sep <= np.maximum(0.045, 0.35 * df['size'] / 60)].sort_values('size', ascending=False, kind='stable')
    return ';'.join(full_name(x) for x in df['label'][:n])


def is_spectrum(name):
    """GRISM / PRISM (slitless spectra): the page and lists keep images only."""
    return bool(re.search(r'grism|prism', str(name), re.I))


def center(region):
    """Mean of the polygon vertices of an s_region (RA, Dec degrees), or (nan, nan)."""
    try:
        nums = [float(x) for x in str(region).replace('POLYGON', ' ').replace('ICRS', ' ').split()]
        ra, dec = np.array(nums[0::2]), np.array(nums[1::2])
        if ra.max() - ra.min() > 180:
            ra = np.where(ra > 180, ra - 360, ra)
        return float(np.mean(ra) % 360), float(np.mean(dec))
    except (ValueError, IndexError):
        return np.nan, np.nan


def is_calib(title):
    t = title.lower()
    return any(k in t for k in CALIB)


def file_url(obs_id, suffix, row=None):
    """The file on MAST when the csv row says S3 lacks it, else the public S3 copy (level 3 names start with a 6-character part: r01060_p_..., level 2: r0106001001001001001_0001_...)."""
    if row is not None and (row['base'] or obs_id.split('_')[2] in str(row['mast_visits']).split(';')):
        return f'{MAST_FILE}{obs_id}_{suffix}'
    level = 3 if len(obs_id.split('_')[0]) == 6 else 2
    return f'{S3}{int(obs_id[1:6])}/L{level}/{obs_id}_{suffix}'


def preview_url(obs_id, row=None):
    return file_url(obs_id, 'preview.png', row)


def downloadable(obs_id, row=None):
    try:
        req = urllib.request.Request(preview_url(obs_id, row), headers={'Range': 'bytes=0-15'})
        with OPENER.open(req, timeout=60) as r:
            return r.read(8).startswith(b'\x89PNG')
    except Exception as e:
        log(f'preview not downloadable ({e})')
        return False


class _Redirect(urllib.request.HTTPRedirectHandler):
    """MAST answers with a signed Amazon address that spells out port 443; sent on in the Host header, it breaks the signature."""
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return super().redirect_request(req, fp, code, msg, headers, newurl.replace('.amazonaws.com:443/', '.amazonaws.com/'))


OPENER = urllib.request.build_opener(_Redirect)  # for the files (S3 or MAST)


# ---------- csv ----------
def grid_label(ra, dec):
    """A field label in the style of the skycell projection regions (083m06) from a position."""
    return f"{int(round(ra)) % 360:03d}{'p' if dec >= 0 else 'm'}{int(round(abs(dec))):02d}" if np.isfinite(ra) else 'unknown'


def assign_fields(df, old):
    """Field of each observation: level 3, the projection region of its skycell (083m06 in ..._083m06x47y63_f213);
    level 2, the nearest level-3 field of the same program (this batch or the csv) within FIELD_DEG, else a label
    from its own position. Programs with several fields (e.g. Orion and another pointing) get a card per field."""
    c = np.array([center(r) for r in df['s_region']]) if len(df) else np.zeros((0, 2))
    df = df.assign(ra=c[:, 0], dec=c[:, 1])
    cell = df['obs_id'].map(cell_of)
    df['field'] = [x[1] if x else '' for x in cell]
    sep = lambda a, b: np.hypot(((a[0] - b[0] + 180) % 360 - 180) * np.cos(np.radians(a[1])), a[1] - b[1])
    known = {}  # proposal_id: {field: (ra, dec, radius)}, level-3 fields already in the csv
    if len(old):
        for _, r in old[old['level'].astype(int) == 3].iterrows():
            if str(r['ra']) not in ('', 'nan'):
                rad = float(r['radius']) if str(r.get('radius', '')) not in ('', 'nan') else 0.0
                known.setdefault(r['proposal_id'], {})[r['field']] = (float(r['ra']), float(r['dec']), rad)
    # one field may straddle projection regions (Fornax A: 052m38 and 048m38; the Kepler field, ~30 regions): regions
    # of a program whose tiles touch (FIELD_TOUCH) or whose centers are close (FIELD_LINK) are one field, named after
    # an earlier run's field there, else after its region with the most tiles
    l3 = df[(df['level'] == 3) & (df['field'] != '')]
    for prop, gp in l3.groupby('proposal_id'):
        regs = gp.groupby('field').agg(ra=('ra', 'median'), dec=('dec', 'median'), n=('obs_id', 'size')).sort_values('n', ascending=False)
        up = {r: r for r in regs.index}

        def root(r):
            while up[r] != r:
                r = up[r]
            return r
        ra0 = np.nanmedian(gp['ra'])
        x = ((gp['ra'] - ra0 + 180) % 360 - 180) * np.cos(np.radians(gp['dec']))
        cells = {}  # (i, j) of a FIELD_TOUCH grid -> regions with a tile there
        for i, j, reg in zip(np.floor(x / FIELD_TOUCH), np.floor(gp['dec'] / FIELD_TOUCH), gp['field']):
            if np.isfinite(i) and np.isfinite(j):
                cells.setdefault((int(i), int(j)), set()).add(reg)
        pairs = set()
        for (i, j), rs in cells.items():
            for di in (-1, 0, 1):
                for dj in (-1, 0, 1):
                    pairs.update((a, b) for a in rs for b in cells.get((i + di, j + dj), ()) if a != b)
        regl = list(regs.index)
        pairs.update((a, b) for k, a in enumerate(regl) for b in regl[k + 1:]
                     if sep(tuple(regs.loc[a, ['ra', 'dec']]), tuple(regs.loc[b, ['ra', 'dec']])) < FIELD_LINK)
        for a, b in pairs:
            ra_, rb = root(a), root(b)
            if ra_ != rb:  # the root is the region with more tiles (earlier in regs)
                lo, hi = sorted((ra_, rb), key=regl.index)
                up[hi] = lo
        name = {}
        for reg in regl:
            top = root(reg)
            if top not in name:
                pos = tuple(regs.loc[top, ['ra', 'dec']])
                # an earlier card whose files reach this far (a later release of the Kepler field joins its card)
                near = sorted((sep(pos, p), f) for f, p in known.get(prop, {}).items() if sep(pos, p) < max(FIELD_LINK, p[2]))
                name[top] = near[0][1] if near else top
                known.setdefault(prop, {}).setdefault(name[top], pos + (0.0,))
            name[reg] = name[top]
        df.loc[gp.index, 'field'] = gp['field'].map(name)
    for i in np.nonzero(df['field'].values == '')[0]:
        ra, dec, prop = df['ra'].iat[i], df['dec'].iat[i], df['proposal_id'].iat[i]
        best, dmin = None, FIELD_DEG
        for field, (fra, fdec, _) in known.get(prop, {}).items():
            d = np.hypot(((ra - fra + 180) % 360 - 180) * np.cos(np.radians(dec)), dec - fdec) if np.isfinite(ra) else np.inf
            if d < dmin:
                best, dmin = field, d
        df.iat[i, df.columns.get_loc('field')] = best or grid_label(ra, dec)
    return df


def cover_radius(c, ra, dec, level):
    """Degrees from (ra, dec) to the farthest file center, plus half a file diagonal (level-3 tile 4.6',
    level-2 detector 7.5')."""
    c = c[np.isfinite(c).all(1)]
    if not len(c) or not np.isfinite(ra):
        return ''
    r = np.degrees(np.arccos(np.clip(np.sin(np.radians(c[:, 1])) * np.sin(np.radians(dec)) + np.cos(np.radians(c[:, 1]))
                                     * np.cos(np.radians(dec)) * np.cos(np.radians(c[:, 0] - ra)), -1, 1))).max()
    return round(float(r) + (0.055 if int(level) == 3 else 0.09), 3)


def summarize(df, old=None):
    """New observations -> one row per KEY (COLUMNS)."""
    rows = []
    t = lambda mjd: Time(float(mjd), format='mjd').datetime.strftime(TFMT)
    if 'field' not in df:
        df = assign_fields(df, old if old is not None else pd.DataFrame(columns=COLUMNS))
    for (prop, title, target, field, lev), g in df.groupby(['proposal_id', 'obs_title', 'target_name', 'field', 'level']):
        g = g.sort_values('obs_id')
        c = g[['ra', 'dec']].to_numpy(float)
        ra, dec = np.nanmedian(c[:, 0]), np.nanmedian(c[:, 1])
        mid = g['obs_id'].iloc[int(np.nanargmin(np.hypot((c[:, 0] - ra) * np.cos(np.radians(dec)), c[:, 1] - dec)))] \
            if np.isfinite(c).all(1).any() else g['obs_id'].iloc[len(g) // 2]
        rows.append(dict(proposal_id=prop, title=title, target=target, field=field, pi=g['proposal_pi'].iloc[0], level=int(lev),
                         calib=int(is_calib(title)), files=len(g), filters=';'.join(sorted(set(g['filters']))),
                         exptime_min=round(float(g['t_exptime'].min()), 1), exptime_max=round(float(g['t_exptime'].max()), 1),
                         first_release=t(g['t_obs_release'].min()), last_release=t(g['t_obs_release'].max()),
                         observed_min=t(g['t_min'].min()), observed_max=t(g['t_min'].max()),
                         ra='' if np.isnan(ra) else round(ra, 5), dec='' if np.isnan(dec) else round(dec, 5),
                         middle=mid, thumbs=';'.join(pick_thumbs(g, ra, dec)), previews=0, tiles='', radius=cover_radius(c, ra, dec, lev),
                         positions='', base='', mast_visits='', objects=''))
    return pd.DataFrame(rows, columns=COLUMNS)


def pick_thumbs(g, ra, dec, n=THUMBS):
    """Up to n obs_ids near the field center, filters in turn (short to long wavelength): with 4 filters, the
    central patch in each filter, then the next patch in each."""
    g = g.assign(d=np.hypot(((g['ra'] - ra + 180) % 360 - 180) * np.cos(np.radians(dec)), g['dec'] - dec).fillna(1e9))
    by = [list(x.sort_values('d')['obs_id']) for _, x in sorted(g.groupby('filters'), key=lambda kv: filter_wave(kv[0]))]
    out = []
    for i in range(max(map(len, by))):
        out += [b[i] for b in by if i < len(b)]
        if len(out) >= n:
            break
    return out[:n]


def filter_wave(f):
    m = re.search(r'(\d+)', str(f))
    return int(m.group(1)) if m else 9999  # GRISM, PRISM last


def tile_file(prop, field, title, target, level=3):
    """Path in the Hugging Face dataset of a card's file list (title and target: programs reuse fields; level 2: _L2)."""
    import hashlib
    h = hashlib.sha1(f'{title}|{target}'.encode()).hexdigest()[:6]
    return f'tiles/{prop}_{field}_{h}{"_L2" if int(level) == 2 else ""}.csv.gz'


TILE_COLUMNS = ['obs_id', 'ra', 'dec', 'v']  # filter, visit and sky cell are in the name; v: pipeline version (level 3)
INDEX_COLUMNS = ['file', 'proposal_id', 'title', 'target', 'field', 'level', 'filters', 'tiles', 'ra', 'dec', 'radius', 'first_release',
                 'last_release']


def gz_bytes(text):
    import gzip
    import io
    buf = io.BytesIO()
    with gzip.GzipFile(filename='', fileobj=buf, mode='wb', compresslevel=9, mtime=0) as f:
        f.write(text.encode())  # no time stamp: an unchanged list stays byte-identical
    return buf.getvalue()


def hf_get(path):
    """A file of the dataset (bytes, gzip unpacked), None if missing. With the token when there is one (a higher rate
    limit); "too many requests", server errors and timeouts are retried, so a busy moment does not stop the run."""
    import gzip
    import urllib.error
    req = urllib.request.Request(HF_URL + path)
    if os.environ.get('HF_ROMAN'):
        req.add_header('Authorization', f"Bearer {os.environ['HF_ROMAN']}")
    for attempt in range(5):
        try:
            b = urllib.request.urlopen(req, timeout=120).read()
            break
        except urllib.error.HTTPError as e:
            if e.code in (401, 404):
                return None
            if e.code != 429 and e.code < 500 or attempt == 4:
                raise
            wait = int(e.headers.get('Retry-After') or 0) if str(e.headers.get('Retry-After', '')).isdigit() else 0
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            if attempt == 4:
                raise
            wait = 0
        wait = min(max(wait, 10 * 2 ** attempt), 300)
        log(f'Hugging Face {path}: retry in {wait} s')
        time.sleep(wait)
    return gzip.decompress(b) if b[:2] == b'\x1f\x8b' else b


def hf_put(files, message):
    """Upload {path: bytes} to the dataset in one commit (token: HF_ROMAN)."""
    from huggingface_hub import CommitOperationAdd, HfApi
    HfApi(token=os.environ['HF_ROMAN']).create_commit(
        repo_id=HF_REPO, repo_type='dataset', commit_message=message,
        operations=[CommitOperationAdd(path_in_repo=k, path_or_fileobj=v) for k, v in files.items()])


def s3_obs_ids(prop, level):
    """Names of the public level-3 coadds / level-2 cal files of a program on S3 (roman/public/{program}/L{level}/)."""
    pre, suf = f'roman/public/{int(prop)}/L{level}/', '_coadd.asdf' if int(level) == 3 else '_cal.asdf'
    out, tok = [], ''
    while True:
        u = 'https://stpubdata.s3.amazonaws.com/?list-type=2&prefix=' + urllib.parse.quote(pre) + \
            (f'&continuation-token={urllib.parse.quote(tok)}' if tok else '')
        for k in range(3):
            try:
                x = urllib.request.urlopen(u, timeout=300).read().decode()
                break
            except Exception:
                if k == 2:
                    raise
        out += [key[len(pre):-len(suf)] for key in re.findall(r'<Key>([^<]*)</Key>', x) if key.endswith(suf) and not is_spectrum(key)]
        m = re.search(r'<NextContinuationToken>([^<]*)', x)
        if not m:
            return out
        tok = m.group(1)


def asn_info(prop, obs_ids):
    """Level-3 tiles: {obs_id: (ra, dec, code version)} from their association files on S3 (1-2 KB each): the exact sky cell
    center, and the pipeline version, which matters: 1.0.3 tiles are named on a grid with east right, 1.2.0 ones (STScI
    reprocessed them, with more exposures) on the sky cell table's grid, x and y swapped (east left)."""
    from concurrent.futures import ThreadPoolExecutor
    import requests
    ses = requests.Session()
    ses.mount('https://', requests.adapters.HTTPAdapter(pool_maxsize=32))

    def one(o):
        for _ in range(3):
            try:
                j = ses.get(f'{S3}{int(prop)}/L3/{o}_asn.json', timeout=30).json()
                w = j['skycell_wcs_info']
                return o, (round(w['ra_center'], 4), round(w['dec_center'], 4), j.get('code_version', ''))
            except Exception:
                pass
        return o, None
    with ThreadPoolExecutor(32) as ex:
        return {o: v for o, v in ex.map(one, obs_ids) if v}


def tile_lists(df, csv, upload=True):
    """File lists of science cards (level 3 tiles, level 2 exposures) on Hugging Face (HF_REPO), kept for good: every file ever seen of a card
    (obs_id, center), and index.csv, one row per card ever listed, for Color Lab. Returns csv with the 'tiles' column
    (path in the dataset; empty when the list is not there)."""
    import io
    csv = csv.assign(tiles='', positions='')
    t = lambda mjd: Time(float(mjd), format='mjd').datetime.strftime(TFMT)
    idx = hf_get('index.csv')
    idx0 = idx
    idx = pd.read_csv(io.BytesIO(idx), dtype=str, keep_default_na=False) if idx else pd.DataFrame(columns=INDEX_COLUMNS)
    files, there = {}, set()
    keys = ['proposal_id', 'obs_title', 'target_name', 'field', 'level']
    mast = {k: g for k, g in df.groupby(keys)} if len(df) else {}
    sci = csv[csv['calib'].astype(int) == 0]

    def add_index():  # index.csv into the next upload, when it differs from the one read at the start (a few KB)
        out = idx.reindex(columns=INDEX_COLUMNS).fillna('').astype(str)
        out.loc[out['level'] == '', 'level'] = '3'  # lists before level 2 was added
        itext = out.sort_values(['last_release', 'file'], ascending=[False, True])[INDEX_COLUMNS].to_csv(index=False).encode()
        if itext != idx0:
            files['index.csv'] = itext

    def flush(what):  # upload after each program, so a stopped run keeps what it did
        if files and upload and os.environ.get('HF_ROMAN'):
            try:
                hf_put(files, f'{what}: {len(files)} file(s) updated')
                there.update(files)
                log(f'{what}: {len(files)} tile list file(s) uploaded to {HF_REPO}')
            except Exception as e:
                log(f'{what}: Hugging Face upload failed: {e}')
        elif files:
            log(f'{what}: {len(files)} tile list file(s) not uploaded (dry run or no HF_ROMAN)')
        files.clear()
    for (prop, lev), cards in sci.groupby(['proposal_id', 'level']):
        lev = int(lev)
        lists = {}  # csv index -> [path, old bytes, rows]
        for i, r in cards.iterrows():
            path = tile_file(prop, r['field'], r['title'], r['target'], lev)
            g = mast.get((prop, r['title'], r['target'], r['field'], lev))
            rows = pd.DataFrame({'obs_id': g['obs_id'].values, 'ra': g['ra'].round(4).values, 'dec': g['dec'].round(4).values, 'v': g['v'].values}) \
                if g is not None else pd.DataFrame(columns=TILE_COLUMNS)
            old = hf_get(path)
            if old:
                there.add(path)
                rows = pd.concat([rows, pd.read_csv(io.BytesIO(old), dtype={'v': str})]).drop_duplicates('obs_id', keep='last')
                rows = rows[~rows['obs_id'].map(is_spectrum)]
            lists[i] = [path, old, rows]
        # the public S3 copy is the full inventory (MAST lists only part of it): its files join the card of their visit,
        # else of their sky region (level 3), else the program's only card
        try:
            s3 = s3_obs_ids(prop, lev)
        except Exception as e:
            log(f'S3 listing of program {prop} level {lev} failed: {e}')
            s3 = None
        if s3 == [] and lev == 3:  # public on MAST but not copied to S3 (program 1022 in 2026-12): files from MAST
            log(f'program {prop}: no files on S3, MAST links')
            for i in lists:
                csv.at[i, 'base'] = MAST_FILE
        s3 = s3 or []
        known = {o for _, _, rows in lists.values() for o in rows['obs_id']}
        extra = [o for o in s3 if o not in known]
        if extra:
            vis = (lambda o: o.split('_')[0]) if lev == 2 else (lambda o: o.split('_')[2])
            reg = lambda o: o.split('_')[3][:6] if lev == 3 and len(o.split('_')) > 3 else None
            by_vis = {vis(o): i for i, (_, _, rows) in lists.items() for o in rows['obs_id']}
            by_reg = {reg(o): i for i, (_, _, rows) in lists.items() for o in rows['obs_id'] if reg(o)}
            add = {i: [] for i in lists}
            for o in extra:
                i = by_vis.get(vis(o), by_reg.get(reg(o), next(iter(lists)) if len(lists) == 1 else None))
                if i is not None:
                    add[i].append(o)
            for i, obs in add.items():
                if obs:
                    lists[i][2] = pd.concat([lists[i][2], pd.DataFrame({'obs_id': obs, 'ra': np.nan, 'dec': np.nan})], ignore_index=True)
            log(f'program {prop} level {lev}: {sum(map(len, add.values()))} of {len(extra)} files only on S3 added')
        for i, (path, old, rows) in lists.items():
            r = csv.loc[i]
            if not len(rows):
                continue
            rows = rows.reindex(columns=TILE_COLUMNS).reset_index(drop=True).astype({'v': object})
            if lev == 3:  # center and version of new tiles from their association files
                on_s3 = set(s3)
                need = rows.index[(rows['v'].isna() | (rows['v'].astype(str) == '')) & rows['obs_id'].isin(on_s3)]
                info = asn_info(prop, rows.loc[need, 'obs_id'].tolist()) if len(need) else {}
                for j in need:
                    if rows.at[j, 'obs_id'] in info:
                        rows.loc[j, ['ra', 'dec', 'v']] = info[rows.at[j, 'obs_id']]
                if len(need):
                    log(f'{path}: {len(info)} of {len(need)} association files read')
            else:
                rows['v'] = ''
            data = gz_bytes(rows.sort_values('obs_id')[TILE_COLUMNS].to_csv(index=False))
            if old is None or gz_bytes(old.decode()) != data:
                files[path] = data
            filts = sorted({o.split('_')[-1].upper() for o in rows['obs_id']}, key=filter_wave)
            csv.at[i, 'files'], csv.at[i, 'filters'] = len(rows), ';'.join(filts)
            if lev == 3:  # distinct tile centers (both pipelines' names of a sky cell have the same center)
                csv.at[i, 'objects'] = card_objects(rows['ra'], rows['dec'])
                xy = rows[['ra', 'dec']].astype(float).round(3)
                csv.at[i, 'positions'] = len(xy.dropna().drop_duplicates()) + rows.loc[xy['ra'].isna(), 'obs_id'].map(lambda o: o.split('_')[3] if o.count('_') > 3 else o).nunique()
            prev = idx[idx['file'] == path]
            first = min([r['first_release']] + list(prev['first_release']))
            last = max([r['last_release']] + list(prev['last_release']))
            c = rows[['ra', 'dec']].dropna().to_numpy(float)
            ra, dec = (float(np.median(c[:, 0])), float(np.median(c[:, 1]))) if len(c) else (np.nan, np.nan)
            rec = dict(file=path, proposal_id=prop, title=r['title'], target=r['target'], field=r['field'], level=lev,
                       filters=';'.join(filts), tiles=len(rows), ra='' if np.isnan(ra) else round(ra, 3),
                       dec='' if np.isnan(dec) else round(dec, 3), radius=cover_radius(c, ra, dec, lev),
                       first_release=first, last_release=last)
            idx = pd.concat([idx[idx['file'] != path], pd.DataFrame([rec])], ignore_index=True)
        # the index goes up with each program's lists, so Color Lab finds a program as soon as it is uploaded
        if files:
            add_index()
        flush(f'program {prop} level {lev}')
    add_index()
    flush('index')
    sci = csv['calib'].astype(int) == 0
    paths = [tile_file(*k) for k in zip(csv['proposal_id'], csv['field'], csv['title'], csv['target'], csv['level'])]
    csv['tiles'] = [p if ok and p in there else '' for p, ok in zip(paths, sci)]
    return csv


def s3_arrived(csv, upload=True):
    """Cards of a program that was only on MAST (base set): once the public S3 copy has it, the files come from S3 again
    (FITS cutouts, Color Lab), and their lists get the S3 extras, centers and pipeline versions."""
    only_mast = csv['base'].astype(str) != ''
    for prop in csv.loc[only_mast, 'proposal_id'].unique():
        try:
            if not s3_obs_ids(prop, 3):
                continue
        except Exception as e:
            log(f'S3 check of program {prop} failed: {e}')
            continue
        rows = only_mast & (csv['proposal_id'] == prop)
        log(f'program {prop} is on S3 now: S3 links, file lists refreshed')
        new = tile_lists(pd.DataFrame(), csv[rows].assign(base=''), upload=upload)
        csv.loc[new.index, new.columns] = new
    return csv


def mast_visits(csv, new):
    """Fill mast_visits: S3 gets the files days to weeks after MAST, visit by visit. Checked every run: the visits of this
    run's tiles, and those the earlier csv had as missing."""
    from concurrent.futures import ThreadPoolExecutor
    seen = {k: {o.split('_')[2] for o in g['obs_id']} for k, g in new.groupby(['proposal_id', 'obs_title', 'target_name', 'field'])} if len(new) else {}
    old, todo = {}, {}
    for i, r in csv.iterrows():
        old[i] = {v for v in str(r['mast_visits']).split(';') if v}
        if not r['base'] and int(r['level']) == 3:  # base: the whole program is only on MAST
            todo[i] = old[i] | seen.get((r['proposal_id'], r['title'], r['target'], r['field']), set())

    def on_s3(pv):  # None: the check failed
        pre = f'roman/public/{int(pv[0])}/L3/r{int(pv[0]):05d}_p_{pv[1]}_'
        for _ in range(3):
            try:
                x = urllib.request.urlopen('https://stpubdata.s3.amazonaws.com/?list-type=2&max-keys=1&prefix=' + pre, timeout=60).read()
                return b'<Key>' in x
            except Exception:
                time.sleep(2)
        return None
    pairs = sorted({(csv.at[i, 'proposal_id'], v) for i, vs in todo.items() for v in vs})
    with ThreadPoolExecutor(16) as ex:
        there = dict(zip(pairs, ex.map(on_s3, pairs)))
    csv = csv.copy()
    arrived = []
    for i in csv.index:
        miss = {v for v in todo.get(i, ()) if there[csv.at[i, 'proposal_id'], v] is False or
                (there[csv.at[i, 'proposal_id'], v] is None and v in old[i])}
        csv.at[i, 'mast_visits'] = ';'.join(sorted(miss))
        if old[i] - miss and not csv.at[i, 'base']:
            arrived.append(f"{csv.at[i, 'proposal_id']} {csv.at[i, 'field']}")
    log(f"S3: {sum(v is False for v in there.values())} of {len(pairs)} visits only on MAST" + (f"; arrived on S3: {', '.join(arrived)}" if arrived else ''))
    return csv


def keep_old(csv, old):
    """Cards never age out: cards of the previous csv that this run's window (KEEP_DAYS) did not see are kept as they
    were (file lists, counts), and cards seen in both keep the earliest / latest times and exposures of the two."""
    if not len(old):
        return csv
    old = old.reindex(columns=COLUMNS).fillna('')
    key = lambda d: d[KEY].astype(str).agg('|'.join, axis=1)
    ko, kn = key(old), key(csv) if len(csv) else pd.Series(dtype=str)
    prev = dict(zip(ko, old.to_dict('records')))
    csv = csv.copy()
    for i, k in zip(csv.index, kn):
        o = prev.get(k)
        if not o:
            continue
        for c, f in (('first_release', min), ('observed_min', min), ('last_release', max), ('observed_max', max)):
            v = [x for x in (str(csv.at[i, c]), str(o[c])) if x and x != 'nan']
            csv.at[i, c] = f(v) if v else ''
        for c, f in (('exptime_min', min), ('exptime_max', max)):
            v = [float(x) for x in (csv.at[i, c], o[c]) if str(x) not in ('', 'nan')]
            csv.at[i, c] = f(v) if v else ''
        # the query window holds only part of a long program: the larger count, the wider circle, all filters
        if not csv.at[i, 'tiles']:
            csv.at[i, 'files'] = max(int(csv.at[i, 'files']), int(o['files'] or 0))
            csv.at[i, 'filters'] = ';'.join(sorted({x for y in (csv.at[i, 'filters'], o['filters']) for x in str(y).split(';') if x}, key=filter_wave))
        if str(o['radius']) not in ('', 'nan') and float(o['radius']) > float(csv.at[i, 'radius'] or 0):
            for c in ('ra', 'dec', 'radius'):
                csv.at[i, c] = o[c]
        csv.at[i, 'mast_visits'] = o['mast_visits']
        csv.at[i, 'objects'] = csv.at[i, 'objects'] or o['objects']
    rest = old[~ko.isin(set(kn)) & (old['level'].astype(str) == '3')]  # level 2 is no longer listed
    return pd.concat([csv, rest], ignore_index=True) if len(rest) else csv


def read_csv():
    if os.path.isfile(CSV) and os.path.getsize(CSV):
        df = pd.read_csv(CSV, dtype={'proposal_id': str, 'title': str, 'target': str, 'field': str, 'pi': str}, keep_default_na=False)
        if {'proposal_id', 'title', 'target', 'field', 'level'} <= set(df.columns):  # older csv: missing columns empty
            df = df.reindex(columns=COLUMNS, fill_value='')
            # images only: no spectrum previews, no cards of spectra alone
            df['thumbs'] = df['thumbs'].map(lambda t: ';'.join(o for o in str(t).split(';') if o and not is_spectrum(o)))
            df['filters'] = df['filters'].map(lambda f: ';'.join(x for x in str(f).split(';') if not is_spectrum(x)))
            return df[df['filters'] != ''].reset_index(drop=True)
    return pd.DataFrame(columns=COLUMNS)


def read_state():
    try:
        with open(STATE) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


# ---------- coadds ----------
def _open_range(url, a, b):
    """Open bytes a..b of a file; MAST now and then refuses one (403) among many: retry before giving up on ranges."""
    req = urllib.request.Request(url, headers={'Range': f'bytes={a}-{b}'})
    for wait in (3, 10, 30, None):
        try:
            return OPENER.open(req, timeout=600)
        except OSError:  # HTTPError, URLError, timeouts
            if wait is None:
                raise
            time.sleep(wait)


def _get(url, a, b):
    with _open_range(url, a, b) as r:
        if r.status != 206:
            raise IOError('no range support')
        return r.read()


def read_coadd(url, path):
    """(data float32, wcsinfo dict, bytes downloaded) of a level-3 coadd. With HTTP ranges, only the tree, the block
    headers and the data block are fetched into a sparse local copy (the arrays are lz4-compressed, so a block is the
    smallest piece); else the whole file."""
    import asdf
    warnings.simplefilter('ignore')  # Roman tags without roman_datamodels: plain dicts are enough here
    got = 0
    try:
        with _open_range(url, 0, 0) as r:
            size = int(r.headers['Content-Range'].split('/')[-1])
        tail = _get(url, max(0, size - 65536), size - 1)
        offs = [int(x) for x in re.findall(rb'^- (\d+)', tail[tail.rfind(b'#ASDF BLOCK INDEX'):], re.M)]
        head = _get(url, 0, offs[0] - 1)
        got = len(tail) + len(head)
        with open(path, 'wb') as f:
            f.truncate(size)
            f.write(head)
            f.seek(size - len(tail))
            f.write(tail)
            # asdf checks the block headers against the index: fetch them in runs (a coadd has ~150 small metadata
            # blocks next to each other, then the large arrays), one request per run of headers less than 1 MB apart
            spans = []
            for o in offs:
                if spans and o - spans[-1][1] < 2 ** 20:
                    spans[-1][1] = o + 64
                else:
                    spans.append([o, o + 64])
            for a, b in spans:
                h = _get(url, a, min(b, size) - 1)
                got += len(h)
                f.seek(a)
                f.write(h)
        with asdf.open(path, lazy_load=True, memmap=False, validate_checksums=False) as af:
            src = af['roman']['data']._source
        end = (offs + [size - len(tail)])[src + 1]
        blk = _get(url, offs[src], end - 1)
        got += len(blk)
        with open(path, 'r+b') as f:
            f.seek(offs[src])
            f.write(blk)
    except (IOError, ValueError, IndexError, KeyError, AttributeError) as e:
        log(f'  range read failed ({e}): whole file')
        with OPENER.open(url, timeout=1800) as r, open(path, 'wb') as f:
            while True:
                b = r.read(1 << 24)
                if not b:
                    break
                f.write(b)
                got += len(b)
    with asdf.open(path, lazy_load=True, memmap=False, validate_checksums=False) as af:
        data = np.array(af['roman']['data'], np.float32)
        info = dict(af['roman']['meta']['wcsinfo'])
    os.remove(path)
    return data, info, got


def block_mean(a, f):
    ny, nx = a.shape
    py, px = -ny % f, -nx % f
    a = np.pad(a, ((0, py), (0, px)), constant_values=np.nan)
    b = a.reshape((ny + py) // f, f, (nx + px) // f, f)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return np.nanmean(b, (1, 3)).astype(np.float32)


def cell_of(obs_id):
    """r01060_p_v01001001003001_052m38x59y38_f158 -> ('v01001001003001', '052m38', 59, 38, 'f158')."""
    m = re.search(r'_(v\d+)_(\d{3}[pm]\d\d)x(\d+)y(\d+)_(f\d+)', obs_id)
    return (m.group(1), m.group(2), int(m.group(3)), int(m.group(4)), m.group(5)) if m else None


def rgb_filters(filts):
    """At most 3 filters, long to short: the longest, the one nearest the middle, the shortest."""
    filts = sorted(filts, key=lambda k: -int(k[1:]))
    if len(filts) > 3:
        mid = (int(filts[0][1:]) + int(filts[-1][1:])) / 2
        filts = [filts[0], min(filts[1:-1], key=lambda k: abs(int(k[1:]) - mid)), filts[-1]]
    return filts


def card_tiles(tiles):
    """tiles: DataFrame obs_id, ra, dec of one card's level-3 data. -> the tiles in its (at most 3) mosaic filters, only at sky
    positions that all these filters have (if there are any), with visit, region, cell, filt and pos."""
    c = tiles['obs_id'].map(cell_of)
    t = tiles[c.notna()].assign(visit=c.str[0], region=c.str[1], cell=[x[1:4] for x in c.dropna()], filt=c.str[4]).dropna(subset=['ra', 'dec'])
    t = t.assign(pos=t['ra'].round(3).astype(str) + ' ' + t['dec'].round(3).astype(str))  # both pipelines' names of a tile
    filts = rgb_filters(t['filt'].unique())
    t = t[t['filt'].isin(filts)]
    n = t.groupby('pos')['filt'].nunique()
    if (n == len(filts)).any():
        t = t[t['pos'].isin(n.index[n == len(filts)])]
    return t


def main_object(tiles):
    """The object to center a card's mosaic on: the largest of OpenNGC (from 1 arcmin), else the largest LEDA galaxy (from
    LEDA_MIN), with its center in one of the tiles. -> (label, ra, dec) or None."""
    sys.path.insert(0, HERE)
    import catalogs
    t = card_tiles(tiles).drop_duplicates('pos')
    if not len(t):
        return None
    ra, dec = t['ra'].to_numpy(float), t['dec'].to_numpy(float)
    ra0, dec0 = (ra[0] + np.median((ra - ra[0] + 180) % 360 - 180)) % 360, np.median(dec)
    half = 1.4 * TILE_STEP * PIXEL / 7200  # to the corners of a tile: the Tarantula's center is where four tiles meet

    def largest(df, smallest):
        df = df.assign(size=pd.to_numeric(df['size'], errors='coerce'))
        df = df[(df['size'] >= smallest) & ~df['otype'].isin(NOT_NAMED)].sort_values('size', ascending=False, kind='stable')
        for _, o in df.iterrows():
            if (np.hypot(((ra - o['ra'] + 180) % 360 - 180) * np.cos(np.radians(o['dec'])), dec - o['dec']) < half).any():
                return full_name(catalogs.short_label(o['label'], o['ids'])), float(o['ra']), float(o['dec'])
    rad = np.hypot(((ra - ra0 + 180) % 360 - 180) * np.cos(np.radians(dec0)), dec - dec0).max() + half
    found = largest(catalogs.openngc(ra0, dec0, rad), 1)
    if not found:
        try:
            found = largest(catalogs.leda(ra0, dec0, min(rad, 1.5)), LEDA_MIN)
        except Exception as e:
            log(f'LEDA failed, mosaic at the middle of the field: {e}')
    return found


def choose_tiles(tiles, most=MAX_TILES, at=None):
    """tiles: DataFrame obs_id, ra, dec of one card's level-3 data. -> {filter: [obs_id]}, projection regions, block factor.
    The same sky positions in each of the (at most 3) filters: a square of `most` (25, 16, 9, 4, 1), the one nearest to `at`
    (ra, dec; None: the middle of the card) of those with (nearly) all their tiles. A large field takes many visits, each a
    patch of its own: a position gets the tiles of all its visits (up to MAX_VISITS), averaged, as one may cover only a corner."""
    t = card_tiles(tiles)
    x = (t['ra'] - t['ra'].iloc[0] + 180) % 360 - 180  # no jump at RA 0
    ra0, dec0 = t['ra'].iloc[0] + x.median(), t['dec'].median()
    cos, step = np.cos(np.radians(dec0)), TILE_STEP * PIXEL / 3600
    t = t.assign(x=((t['ra'] - ra0 + 180) % 360 - 180) * cos, y=t['dec'] - dec0)
    p = t.groupby('pos')[['x', 'y']].first()
    xy = p.to_numpy(float)
    goal = np.zeros(2) if at is None else np.array([((at[0] - ra0 + 180) % 360 - 180) * cos, at[1] - dec0])
    # far from its reference point a region's grid is turned on the sky: the angle, from the neighbours near the goal
    close = xy[np.hypot(*(xy - goal).T).argsort()[:49]]
    d = (close[:, None] - close[None]).reshape(-1, 2)
    d = d[np.abs(np.hypot(*d.T) / step - 1) < 0.1]
    turn = np.angle(np.exp(4j * np.arctan2(d[:, 1], d[:, 0])).sum()) / 4 if len(d) else 0
    rot = np.array([[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]])
    uv, goal = xy @ rot, goal @ rot  # along the rows and columns of the tiles
    side = round(np.sqrt(most))
    # the center of a square of an even side is the corner of a tile
    mids = uv if side % 2 else np.concatenate([uv + step / 2 * np.array(q) for q in ((1, 1), (1, -1), (-1, 1), (-1, -1))])
    if at is not None:  # squares with the object in them
        inside = np.abs(mids - goal).max(1) < step * side / 2
        mids = mids[inside] if inside.any() else mids
    near = np.array([min((np.abs(uv - q).max(1) < side / 2 * step).sum(), most) for q in mids])  # capped: regions overlap
    good = mids[near >= 0.9 * near.max()]
    mid = good[np.argmin(np.hypot(*(good - goal).T))]
    d = np.abs(uv - mid).max(1)
    p = p.assign(d=d + 1e-3 * np.hypot(*(uv - mid).T))[d < side / 2 * step].sort_values('d').head(most)
    used = t[t['pos'].isin(p.index)].sort_values('visit', ascending=False)
    out = {f: list(g.groupby('pos').head(MAX_VISITS)['obs_id']) for f, g in used.groupby('filt')}
    span_px = max(np.ptp(used['x']), np.ptp(used['y'])) * 3600 / PIXEL + TILE_STEP + 200
    f = next(d for d in range(2, TILE_STEP + 1) if TILE_STEP % d == 0 and span_px / d <= MAX_SIDE)
    return out, '+'.join(used['region'].value_counts().index), f


def choose_affordable(tiles, row, at=None):
    """choose_tiles; on GitHub a smaller square when more than MAX_MAST_FILES of its files are only on MAST."""
    for most in (MAX_TILES, 16, 9, 4, 1):
        if most > MAX_TILES:
            continue
        by, region, f = choose_tiles(tiles, most, at)
        n = sum(file_url(o, '', row).startswith(MAST_FILE) for obs in by.values() for o in obs)
        if n <= MAX_MAST_FILES or os.environ.get('GITHUB_ACTIONS') != 'true':
            break
    return by, region, f


def mosaic(obs_ids, f, row=None):
    """Stitch level-3 coadds of one filter: each projection region on its own grid (region_mosaic), then, with more than
    one, all on a common north-up grid (bilinear, overlaps averaged). -> data, FITS header text, MB downloaded."""
    from astropy.wcs import WCS
    from scipy.ndimage import map_coordinates
    regions = {}
    for o in obs_ids:
        regions.setdefault(cell_of(o)[1], []).append(o)
    parts, mb = [], 0
    for obs in regions.values():
        img, w, m = region_mosaic(obs, f, row)
        parts.append((img, w))
        mb += m
    if len(parts) > 1:
        s = abs(parts[0][1].wcs.cdelt[0])
        corners = []
        for img, w in parts:
            ny, nx = img.shape
            corners += [w.pixel_to_world_values(x, y) for x in (0, nx - 1) for y in (0, ny - 1)]
        ra, dec = np.array(corners, float).T
        w0 = WCS(naxis=2)
        w0.wcs.ctype = ['RA---TAN', 'DEC--TAN']
        w0.wcs.crval = [(ra[0] + np.mean((ra - ra[0] + 180) % 360 - 180)) % 360, dec.mean()]
        w0.wcs.crpix = [1, 1]
        w0.wcs.cdelt = [-s, s]
        x, y = w0.world_to_pixel_values(ra, dec)
        w0.wcs.crpix = [1 - np.floor(x.min()), 1 - np.floor(y.min())]
        nx, ny = int(np.ceil(np.ptp(x))) + 2, int(np.ceil(np.ptp(y))) + 2
        yy, xx = np.mgrid[:ny, :nx]
        sky = w0.pixel_to_world_values(xx, yy)
        acc, cnt = np.zeros((ny, nx), np.float32), np.zeros((ny, nx), np.uint8)
        for img, w in parts:
            px, py = w.world_to_pixel_values(*sky)
            v = map_coordinates(img, [py, px], order=1, cval=np.nan)
            ok = np.isfinite(v)
            acc[ok] += v[ok]
            cnt += ok
        parts = [(np.where(cnt > 0, acc / np.maximum(cnt, 1), np.nan).astype(np.float32), w0)]
    img, w = parts[0]
    hdr = w.to_header()
    hdr['NAXIS1'], hdr['NAXIS2'] = img.shape[1], img.shape[0]
    return img, hdr.tostring(), mb


def region_mosaic(obs_ids, f, row=None):
    """Stitch level-3 coadds of one filter and projection region: each block-averaged by f and pasted at its pixel
    offset on the region's grid (u = x - x_ref, the same for all its tiles); overlaps averaged.
    -> data (east left, north up, FITS row order), WCS, MB downloaded."""
    from astropy.wcs import WCS
    os.makedirs(OUT, exist_ok=True)
    from concurrent.futures import ThreadPoolExecutor

    def one(o):
        data, info, got = read_coadd(file_url(o, 'coadd.asdf', row), os.path.join(OUT, f'{o}.part.asdf'))
        data[data == 0] = np.nan
        rot = info.get('rotation_matrix')
        if rot is not None and np.asarray(rot, float)[0][0] < 0:  # pipeline 1.2.0: x runs west; flip to 1.0.3's grid
            data = data[:, ::-1]
            info['x_ref'] = data.shape[1] - 1 - info['x_ref']
        log(f'  {o}: {got / 2 ** 20:.0f} MB')
        return block_mean(data, f), info, got / 2 ** 20
    with ThreadPoolExecutor(4) as ex:
        read = list(ex.map(one, obs_ids))
    tiles, mb = [r[:2] for r in read], sum(r[2] for r in read)
    info0 = tiles[0][1]
    u0 = [int(round(-i['x_ref'] - 0.5)) for _, i in tiles]  # u of pixel 0 (x_ref is a half-pixel value)
    v0 = [int(round(-i['y_ref'] - 0.5)) for _, i in tiles]
    U, V = min(u0), min(v0)
    nx = max((u - U) // f + b.shape[1] for (b, _), u in zip(tiles, u0))
    ny = max((v - V) // f + b.shape[0] for (b, _), v in zip(tiles, v0))
    acc = np.zeros((ny, nx), np.float32)
    cnt = np.zeros((ny, nx), np.uint16)
    for (b, _), u, v in zip(tiles, u0, v0):
        i, j = (v - V) // f, (u - U) // f
        ok = np.isfinite(b)
        acc[i:i + b.shape[0], j:j + b.shape[1]][ok] += b[ok]
        cnt[i:i + b.shape[0], j:j + b.shape[1]] += ok
    with np.errstate(invalid='ignore'):
        img = np.where(cnt > 0, acc / np.maximum(cnt, 1), np.nan).astype(np.float32)
    # FITS WCS: a tile is TAN at (ra_ref, dec_ref), CRPIX = x_ref + 1, CDELT = +scale (east to the right); the mosaic
    # pixel i covers u = U + f i ... U + f i + f - 1 (center U + f i + (f - 1) / 2, u = 0 at the reference point)
    s = info0['pixel_scale_ref']
    w = WCS(naxis=2)
    w.wcs.ctype = ['RA---TAN', 'DEC--TAN']
    w.wcs.crval = [info0['ra_ref'], info0['dec_ref']]
    w.wcs.crpix = [(-U - 0.5 - (f - 1) / 2) / f + 1, (-V - 0.5 - (f - 1) / 2) / f + 1]
    w.wcs.cdelt = [s * f, s * f]
    img = img[:, ::-1]  # east left
    w.wcs.crpix[0] = nx + 1 - w.wcs.crpix[0]
    w.wcs.cdelt[0] = -s * f
    return img, w, mb


def color_image(row, tiles, at=None):
    """Color mosaic of a csv row's program. tiles: DataFrame obs_id, ra, dec (level 3). at: (ra, dec) to center on. -> uint8 RGB (top row first),
    filters (R, G, B), tile positions per filter, arcsec per pixel, labels, center."""
    sys.path.insert(0, HERE)
    import hst_bot as hb
    cl = hb.cl
    by, region, f = choose_affordable(tiles, row, at)
    filts = rgb_filters(by)
    log(f'mosaic: region(s) {region}, filters {filts}, tiles {[len(by[k]) for k in filts]}, block {f}')
    cl.clear()
    cl.reset_clock()
    names = [f'roman_{k}' for k in filts]
    cl.set_filters({n: [k, int(k[1:]) * 10.0] for n, k in zip(names, filts)})  # F213 = 2.13 um
    total = 0
    for n, k in zip(names, filts):
        img, text, mb = mosaic(by[k], f, row)
        total += mb
        cl._add(n, img, text, 1, True, bg=False)
    log(f'downloaded {total:.0f} MB')
    if len(names) == 1:
        red = green = blue = names
    elif len(names) == 2:
        red, green, blue = names[:1], [], names[1:]
    else:
        red, green, blue = names[:1], names[1:2], names[2:]
    rgb = cl.compose_rgb(red, green, blue, method='rgb', factor=2.0, grey=True, mosaic=True)
    # crop to the data (tiles at the edge of a field are often mostly empty), FITS orientation (row 0 at the bottom)
    ys, xs = np.nonzero(rgb.max(2) > 0)
    pad = 10
    y0, x0 = max(ys.min() - pad, 0), max(xs.min() - pad, 0)
    rgb = rgb[y0:ys.max() + pad + 1, x0:xs.max() + pad + 1]
    ra, dec, rad = cl.footprint(names[0])
    labels = pd.DataFrame()
    try:
        labels = hb.select_labels(hb.frame_labels(names[0], hb.named_objects(ra, dec, rad)), None)
        labels = labels.assign(x=labels['x'] - x0, y=labels['y'] - y0)
        labels = labels[(labels['x'] >= 0) & (labels['y'] >= 0) & (labels['x'] < rgb.shape[1]) & (labels['y'] < rgb.shape[0])]
    except Exception as e:
        log(f'labels failed: {e}')
    img = hb.draw_labels(rgb[::-1], labels) if len(labels) else rgb[::-1]
    n = {k: len({cell_of(o)[1:4] for o in by[k]}) for k in filts}
    return img, filts, n, f * PIXEL, list(labels['label']) if len(labels) else [], (ra, dec)


# ---------- bot ----------
def bsky():
    from atproto import Client
    c = Client()
    c.login(os.environ.get('BNDL_ROMAN') or HANDLE, os.environ['BWORD_ROMAN'])
    return c


def builder(text):
    """'news page' links to the page."""
    from atproto import client_utils
    tb = client_utils.TextBuilder()
    for part in re.split(r'(news page|#Roman)', text):
        if part == 'news page':
            tb.link(part, PAGE_URL)
        elif part == '#Roman':
            tb.tag(part, 'Roman')
        elif part:
            tb.text(part)
    return tb


SENT = {}  # url of a post of this run -> the reference a reply under it needs


def sent(client, p, root=None):
    """Remember what the posting function returned (Bluesky may not find a new post for a while) -> url"""
    from atproto import models
    ref = models.ComAtprotoRepoStrongRef.Main(uri=p.uri, cid=p.cid)
    url = f"https://bsky.app/profile/{client.me.handle}/post/{p.uri.split('/')[-1]}"
    SENT[url] = models.AppBskyFeedPost.ReplyRef(root=root or ref, parent=ref)
    return url


def reply_to(client, url):
    """The reference for a reply under a post, which may be a reply itself; looked up only when it is not a post of this run"""
    from atproto import models
    if url in SENT:
        return SENT[url]
    p = client.get_posts([f"at://{client.me.did}/app.bsky.feed.post/{url.split('/')[-1]}"]).posts[0]
    ref = models.ComAtprotoRepoStrongRef.Main(uri=p.uri, cid=p.cid)
    return models.AppBskyFeedPost.ReplyRef(root=p.record.reply.root if p.record.reply else ref, parent=ref)


def post(client, text, img_bytes, alt, size=None):
    from atproto import models
    ar = models.AppBskyEmbedDefs.AspectRatio(width=size[0], height=size[1]) if size else None
    p = client.send_image(text=builder(text), image=img_bytes, image_alt=alt, image_aspect_ratio=ar)
    return sent(client, p)


def mast_only_text(row, obs_ids):
    """(before, after) the Color Lab link of the reply for files that S3 lacks, None when S3 has them all."""
    late = [file_url(o, '', row).startswith(MAST_FILE) for o in obs_ids]
    if not any(late):
        return None
    if all(late):
        return 'The data is currently only available from MAST (not from S3), so ', ' cannot show it yet.'
    return 'Part of the data is currently only available from MAST (not from S3), so ', ' cannot show all of it yet.'


def reply_mast_only(client, row, url):
    """A reply under the bot's post (url) when Color Lab cannot read the field's files yet. -> its url or ''."""
    from atproto import client_utils
    text = mast_only_text(row, tiles_of(row)['obs_id'])
    if not text:
        return ''
    tb = client_utils.TextBuilder().text(text[0]).link('Color Lab', LAB_URL).text(text[1])
    r = client.send_post(text=tb, reply_to=reply_to(client, url))
    log('reply posted: only on MAST so far')
    return f"https://bsky.app/profile/{client.me.handle}/post/{r.uri.split('/')[-1]}"


def post_intro():
    """The bot's introduction, for pinning: links, not whole URLs."""
    from atproto import client_utils
    client = bsky()
    tb = client_utils.TextBuilder()
    tb.text('A \U0001F916 by ').link('Yuval Harpaz', 'https://bsky.app/profile/yuvharpaz.bsky.social')
    tb.text(' for updates on ').tag('#Roman', 'Roman')
    tb.text(' data. The NASA / STScI archive is checked every 3h, and new releases are announced here. Every release, with previews, tile maps and download links (ASDF and FITS), '
            'is on the ').link('web page', PAGE_URL).text('.')
    p = client.send_post(text=tb)
    return f"https://bsky.app/profile/{client.me.handle}/post/{p.uri.split('/')[-1]}"


def fit(text, limit=BSKY_LIMIT):
    return text if len(text) <= limit else text[:limit - 1] + '…'


def full_name(label):
    """The label with its common name, so a search finds the post by either: NGC 7293 (Helix Nebula)."""
    import catalogs
    df = catalogs.openngc()
    ids = next(iter(df.loc[df['label'] == label, 'ids']), [label])  # M 31 -> also NGC 224
    name = catalogs.nickname([label, *ids])
    return f'{label} ({name})' if name and name != label else label


def objects_near(row, labels=()):
    """Up to 3 named objects (no LEDA / PGC), with common names: nebulae and galaxies larger than the distance to their
    center (NGC 7000 is 2 degrees wide), then those near the field center, best catalogs first, then labels (of a mosaic)."""
    sys.path.insert(0, HERE)
    import catalogs
    import hst_bot as hb
    ra, dec = float(row['ra']), float(row['dec'])
    found = []
    try:
        big = catalogs.openngc(ra, dec, 2)
        size = pd.to_numeric(big['size'], errors='coerce').fillna(0) / 60
        sep = np.hypot(((big['ra'] - ra + 180) % 360 - 180) * np.cos(np.radians(dec)), big['dec'] - dec)
        found += list(big.assign(sep=sep)[(size > 0.15) & (sep < size / 2)].sort_values('sep')['label'])
    except Exception as e:
        log(f'OpenNGC failed: {e}')
    try:
        objs = hb.named_objects(ra, dec, 0.15)
        found += list(objs.sort_values('rank', kind='stable')['label'])
    except Exception as e:
        log(f'SIMBAD failed: {e}')
    found = [x for x in dict.fromkeys([*found, *labels]) if not x.startswith(hb.FAINT)]
    return [full_name(x) for x in found[:3]]


def where(row, names):
    """Start of a post: the objects and the center, so that posts of one program differ and can be found. The coordinates (RA Dec,
    degrees) are numbers only and on a line of their own, for copying."""
    pos = f"{float(row['ra']):.3f} {float(row['dec']):+.3f}"
    return f'{names}\n{pos}' if names else pos


def with_names(text, names):
    """text(names) with as many of the names as fit in a post."""
    for n in range(len(names), -1, -1):
        t = text(', '.join(names[:n]))
        if len(t) <= BSKY_LIMIT:
            return t
    return fit(t)


def read_log():
    if os.path.isfile(LOG):
        return pd.read_csv(LOG, dtype=str, keep_default_na=False).reindex(columns=LOG_COLUMNS, fill_value='')
    return pd.DataFrame(columns=LOG_COLUMNS)


def tiles_of(row):
    """Level-3 obs_id, ra, dec of a csv row: its file list, or (not uploaded) its field in MAST."""
    import io
    b = hf_get(row['tiles']) if row['tiles'] else None
    if b:
        return pd.read_csv(io.BytesIO(b), dtype={'v': str})[['obs_id', 'ra', 'dec']]
    d = pd.DataFrame(search_all([{'fileSetName': f"r{int(row['proposal_id']):05d}_p_*_{row['field']}x*"}]))
    return d.rename(columns={'fileSetName': 'obs_id'})[['obs_id', 'ra', 'dec']]


def small_enough(img, limit=1900000):
    """A preview PNG over Bluesky's 2 MB limit -> JPEG of the same size in pixels, at the best quality that fits."""
    import io
    from PIL import Image
    if len(img) <= limit:
        return img
    im = Image.open(io.BytesIO(img)).convert('RGB')
    for q in (95, 90, 85, 75, 60, 40):
        buf = io.BytesIO()
        im.save(buf, 'JPEG', quality=q)
        if buf.tell() <= limit:
            break
    return buf.getvalue()


def announce_text(row, objs):
    filt = ', '.join(x.lower() for x in str(row['filters']).split(';'))
    return with_names(lambda names: f"\U0001F52D New #Roman data: {where(row, names)}\n{row['title']}, program {row['proposal_id']}, PI {row['pi']}. "
                      f"{row['positions'] or row['files']} level-3 tiles, filters {filt}. {CREDIT}\nTake a look at the news page.", objs)


def run_bot(csv, previews):
    if not os.environ.get('BWORD_ROMAN'):
        log('no BWORD_ROMAN: no posts')
        return
    if not previews:
        log('previews not downloadable yet: no posts')
        return
    lg = read_log()
    # done: announced, or failed 3 times
    news = lg[lg['objects'] == '']  # not the posts of older data (roman_ngc.py)
    tries = news.groupby(['proposal_id', 'title', 'target', 'field'])['announce'].agg(list).to_dict() if len(news) else {}
    done = {k for k, a in tries.items() if len(a) >= 3 or any(x.startswith('http') for x in a)}
    now = dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)
    cand = csv[(csv['level'].astype(int) == 3) & (csv['calib'].astype(int) == 0)]
    cand = cand[np.array([now - dt.datetime.strptime(t, TFMT) < dt.timedelta(days=ANNOUNCE_DAYS) for t in cand['last_release']], bool)]
    cand = cand[np.array([k not in done for k in zip(cand['proposal_id'], cand['title'], cand['target'], cand['field'])], bool)]
    if cand.empty:
        log('no news: nothing posted')
        return
    client = None
    for _, row in cand.sort_values('last_release', ascending=False).head(MAX_POSTS).iterrows():
        rec = {'proposal_id': row['proposal_id'], 'title': row['title'], 'target': row['target'], 'field': row['field'],
               'release': row['last_release'], 'announce': '', 'mosaic': '', 'reply': '', 'objects': ''}
        try:
            client = client or bsky()
            objs = objects_near(row)
            img = small_enough(OPENER.open(preview_url(row['middle'], row), timeout=300).read())
            rec['announce'] = post(client, announce_text(row, objs), img,
                                   f"Roman preview of tile {row['middle']}, program {row['proposal_id']}: {row['title']}")
            log(f"announced {row['title']}: {rec['announce']}")
        except Exception as e:
            rec['announce'] = f'failed: {e}'[:200]
            log(rec['announce'])
        lg = pd.concat([lg, pd.DataFrame([rec])], ignore_index=True)
        lg.to_csv(LOG, index=False)
        if rec['announce'].startswith('http'):
            push_log()  # before the slow mosaic: a run stopped there must not announce again the next time
            try:
                rec['mosaic'] = post_mosaic(client, row)
            except Exception as e:
                rec['mosaic'] = f'failed: {e}'[:200]
                log(rec['mosaic'])
            try:
                rec['reply'] = reply_mast_only(client, row, rec['mosaic'] if rec['mosaic'].startswith('http') else rec['announce'])
            except Exception as e:
                rec['reply'] = f'failed: {e}'[:200]
                log(rec['reply'])
            lg.loc[lg.index[-1], ['mosaic', 'reply']] = [rec['mosaic'], rec['reply']]
            lg.to_csv(LOG, index=False)


def push_log():
    """On GitHub: commit and push the log now, and only it. A failure is logged; the workflow commits the log at the end too."""
    if os.environ.get('GITHUB_ACTIONS') != 'true':
        return
    import subprocess
    git = ['git', '-C', HERE, '-c', 'user.name=actions', '-c', 'user.email=actions@github']
    try:
        for c in (['add', LOG], ['commit', '-m', 'auto update roman bot log', '--', LOG],
                  ['pull', '--no-rebase', '--no-edit', '--autostash'], ['push']):
            subprocess.run(git + c, check=True, capture_output=True, text=True, timeout=120)
        log('bot log pushed')
    except (subprocess.SubprocessError, OSError) as e:
        log(f"bot log not pushed: {e} {getattr(e, 'stderr', '') or ''}"[:400])


def _mosaic_child(row, conn):
    try:
        conn.send((True, make_mosaic(row)))
    except Exception as e:
        conn.send((False, f'{type(e).__name__}: {e}'))


def mosaic_in_time(row, minutes=None):
    """make_mosaic in a process of its own, stopped after MOSAIC_MINUTES (a slow or stuck download cannot be stopped otherwise)."""
    import glob
    import multiprocessing as mp
    minutes = MOSAIC_MINUTES if minutes is None else minutes
    ctx = mp.get_context('spawn')
    here, there = ctx.Pipe(False)
    p = ctx.Process(target=_mosaic_child, args=(row, there), daemon=True)
    p.start()
    there.close()
    try:
        if not here.poll(minutes * 60):
            raise TimeoutError(f'mosaic not ready after {minutes} minutes')
        try:
            ok, res = here.recv()
        except EOFError:
            p.join(10)
            raise RuntimeError(f'mosaic process died, exit code {p.exitcode}') from None
    finally:
        p.terminate()
        p.join(10)
        if p.is_alive():
            p.kill()
        for o in glob.glob(os.path.join(OUT, f"r{int(row['proposal_id']):05d}_*.part.asdf")):  # of a stopped download
            os.remove(o)
    if not ok:
        raise RuntimeError(res)
    return res


def make_mosaic(row):
    """-> jpg path, image size, text, alt."""
    sys.path.insert(0, HERE)
    import bot_common as bc
    import hst_bot as hb
    tiles = tiles_of(row)
    main = main_object(tiles)
    log(f'mosaic centered on {main[0] if main else "the middle of the field"}')
    img, filts, n, scale, labels, (ra, dec) = color_image(row, tiles, main and main[1:])
    row = {**dict(row), 'ra': ra, 'dec': dec}  # of the mosaic: the names and the coordinates in the text
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, re.sub(r'[^\w.+-]', '_', f"{row['proposal_id']}_{row['field']}_{'_'.join(filts)}.jpg"))
    size = hb.save_jpg(img, path)
    tiles = max(n.values())
    names = objects_near(row, labels) or ([main[0]] if main else [])
    text = with_names(lambda names: f"{bc.head('Roman', names or row['title'], ra, dec)}\n{bc.filters_line(filts, row['proposal_id'], row['pi'])}\n"
                      f"{row['title'] + ', ' if names else ''}{tiles} level-3 tiles{' per filter' if len(filts) > 1 else ''}, {scale:.2f}″/pixel.\n"
                      f"{CREDIT}\n{bc.NEWS}", names)
    alt = f"Roman color mosaic{' of ' + ', '.join(names) if names else ''}, program {row['proposal_id']} ({row['title']}), filters {', '.join(filts)}" + \
          (f", labels from {hb.LABEL_SOURCE}: {', '.join(labels)}" if labels else '') + '. Automatic processing.'
    return path, size, text, alt


def post_mosaic(client, row):
    path, size, text, alt = mosaic_in_time(row)
    with open(path, 'rb') as fh:
        url = post(client, text, fh.read(), alt, size)
    log(f'mosaic posted: {url}')
    return url


# ---------- main ----------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--since', help='query observations after this UTC time (ISO) instead of the last KEEP_DAYS')
    ap.add_argument('--dry', action='store_true', help='write the csv only: no posts, no state change')
    ap.add_argument('--no-bot', action='store_true')
    ap.add_argument('--intro', action='store_true', help='post the bot introduction (once; for pinning) and exit')
    ap.add_argument('--mosaic', help='make the mosaic of the csv row "proposal_id|field|title" locally (no post)')
    a = ap.parse_args()
    if a.mosaic:
        prop, field, title = a.mosaic.split('|', 2)
        csv = read_csv()
        row = csv[(csv['proposal_id'] == prop) & (csv['field'] == field) & (csv['title'] == title) & (csv['level'].astype(int) == 3)].iloc[0]
        path, size, text, alt = make_mosaic(row)
        print(path, size, '\n', text, '\n', alt)
        return
    state = read_state()
    if a.intro:
        if state.get('intro'):
            print('introduction already posted:', state['intro'])
            return
        state['intro'] = post_intro()
        with open(STATE, 'w') as f:
            json.dump(state, f, indent=1)
        print('posted:', state['intro'])
        return
    now = Time.now()
    # the whole window every run: MAST adds tiles days after the observation
    since = Time(a.since).mjd if a.since else now.mjd - KEEP_DAYS
    try:
        new = query(since)
    except Exception as e:  # MAST down: keep the cards as they are, but bring the file lists up to date from S3
        log(f'MAST query failed: {type(e).__name__}: {str(e)[:300]}; file lists from S3 only')
        csv = read_csv()
        if len(csv):
            csv = tile_lists(pd.DataFrame(), csv, upload=not a.dry)
            csv.to_csv(CSV, index=False)
        return
    if len(new):
        log(f"{new['proposal_id'].nunique()} programs, {len(new)} tiles")
        new = assign_fields(new, read_csv())  # new files of a card on the page keep its field name
    csv = summarize(new) if len(new) else pd.DataFrame(columns=COLUMNS)
    csv = csv.sort_values(['calib', 'last_release'], ascending=[True, False])
    # file lists and the index for every card queried (--since earlier than KEEP_DAYS backfills them), then the cards
    # of earlier runs: none ages out
    csv = tile_lists(new, csv, upload=not a.dry)
    csv = keep_old(csv, read_csv()).sort_values(['calib', 'last_release'], ascending=[True, False])
    csv = s3_arrived(csv, upload=not a.dry)
    csv = mast_visits(csv, new)
    previews = bool(state.get('previews'))
    if not previews and len(csv):
        row = csv.sort_values('last_release').iloc[-1]
        previews = downloadable(row['middle'], row)
    csv['previews'] = int(previews)
    csv.to_csv(CSV, index=False)
    log(f'{CSV}: {len(csv)} rows, previews downloadable: {previews}')
    if a.dry:
        return
    state['previews'] = previews
    with open(STATE, 'w') as f:
        json.dump(state, f, indent=1)
    if not a.no_bot:
        run_bot(csv, previews)


if __name__ == '__main__':
    main()
