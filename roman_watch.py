"""Watch MAST for new Roman (WFI) level-3 data and keep docs/roman_latest.csv up to date\n(read by the static page docs/roman_latest_release.html: one card per program, up to 8 previews).

Run from cron at :02, :22 and :42 (see roman_watch.sh). Each run:
  - queries MAST (CAOM, obs_collection ROMAN, calib_level 3) for tiles released after BASELINE (the archive froze on
    2026-12-02 ~18:30 UTC, before the first-images event on 2026-12-07),
  - checks whether MAST serves the preview PNGs (until then downloads answer HTTP 400),
  - writes the csv (one row per program: details and up to 8 tile ids for previews hotlinked from MAST) and pushes it\n    when it changed,
  - the first time the page is filled (new tiles and previews that download), posts one message announcing the page on
    the JWST bot accounts (Bluesky Bluehandle / Blueword, Mastodon MOAuth),
  - after that keeps updating the page for UPDATE_HOURS without posting, then removes itself from the crontab.

Options: --dry (no push, no post), --since ISO (another baseline, for testing), --no-post.
"""
import argparse
import datetime as dt
import hashlib
import html
import io
import json
import os
import subprocess
import sys
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd
from astropy.time import Time

REPO = os.path.dirname(os.path.abspath(__file__))
CSV = os.path.join(REPO, 'docs', 'roman_latest.csv')  # read by docs/roman_latest_release.html
STATE = os.path.join(REPO, 'data', 'roman_watch.json')
URL = 'https://yuval-harpaz.github.io/astro/roman_latest_release.html'
BASELINE = '2026-12-02T18:30:00'  # last MAST additions before the freeze
UPDATE_HOURS = 5
THUMBS = 8  # preview thumbnails per program
MAST = 'https://mast.stsci.edu/api/v0/invoke'
DOWNLOAD = 'https://mast.stsci.edu/api/v0.1/Download/file?uri=mast:ROMAN/product/'
CALIB = ['dark', 'cooldown', 'monitor', 'ghost', 'defocus', 'focus', 'prism', 'grism', 'straylight', 'stray light',
         'background', 'flat', 'alignment', 'attenuation', 'ice charac', 'spectrophotometric', 'persistence', 'maintenance',
         'standards', 'stability', 'rcs', 'mpa', 'checkout', 'calibration', 'linearity', 'bias']


def log(msg):
    print(f'{dt.datetime.utcnow():%Y-%m-%d %H:%M:%S} UTC  {msg}', flush=True)


def mast(params, pagesize=50000):
    rows, page = [], 1
    while True:
        req = {'service': 'Mast.Caom.Filtered', 'format': 'json', 'pagesize': pagesize, 'page': page, 'params': params}
        data = urllib.parse.urlencode({'request': json.dumps(req)}).encode()
        r = json.load(urllib.request.urlopen(MAST, data, timeout=600))
        rows += r['data']
        if page >= r['paging'].get('pagesFiltered', 1) or not r['data']:
            return pd.DataFrame(rows)
        page += 1


def query(since):
    cols = 'obsid,obs_id,proposal_id,proposal_pi,obs_title,filters,t_obs_release,t_min,s_region,target_name'
    df = mast({'columns': cols, 'filters': [
        {'paramName': 'obs_collection', 'values': ['ROMAN']},
        {'paramName': 'calib_level', 'values': [3]},
        {'paramName': 't_obs_release', 'values': [{'min': Time(since).mjd, 'max': 99999}]}]})
    if len(df):
        df['release'] = Time(df.t_obs_release.astype(float), format='mjd').datetime
        df['observed'] = Time(df.t_min.astype(float), format='mjd').datetime
        df['obs_title'] = df.obs_title.fillna('').astype(str)
        df['proposal_pi'] = df.proposal_pi.fillna('').astype(str)
    return df


def center(region):
    """Mean of the polygon vertices of an s_region string (RA, Dec in degrees), or (nan, nan)."""
    try:
        nums = [float(x) for x in str(region).replace('POLYGON', ' ').replace('ICRS', ' ').split()]
        ra, dec = np.array(nums[0::2]), np.array(nums[1::2])
        if ra.max() - ra.min() > 180:
            ra = np.where(ra > 180, ra - 360, ra)
        return float(np.mean(ra) % 360), float(np.mean(dec))
    except (ValueError, IndexError):
        return np.nan, np.nan


def preview_url(obs_id):
    return DOWNLOAD + obs_id + '_preview.png'


def downloadable(obs_id):
    """True when MAST serves the preview PNG (checked with the first bytes only)."""
    try:
        req = urllib.request.Request(preview_url(obs_id), headers={'Range': 'bytes=0-15'})
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.read(8).startswith(b'\x89PNG')
    except Exception as e:
        log(f'preview not downloadable ({e})')
        return False


def is_calib(title):
    t = title.lower()
    return any(k in t for k in CALIB)


def groups(df):
    out = []
    for (prop, title), g in df.groupby(['proposal_id', 'obs_title']):
        g = g.sort_values('obs_id')
        idx = np.unique(np.linspace(0, len(g) - 1, min(THUMBS, len(g))).round().astype(int))
        c = np.array([center(r) for r in g.s_region.iloc[idx]])
        out.append(dict(prop=str(prop), title=title or '(no title)', pi=g.proposal_pi.iloc[0], n=len(g),
                        filters=sorted(set(g.filters)), release=g.release.max(), first_release=g.release.min(),
                        observed=(g.observed.min(), g.observed.max()), ra=np.nanmedian(c[:, 0]), dec=np.nanmedian(c[:, 1]),
                        thumbs=list(g.obs_id.iloc[idx]), calib=is_calib(title or '')))
    return sorted(out, key=lambda x: (x['calib'], -x['release'].timestamp()))


COLUMNS = ['proposal_id', 'title', 'pi', 'calib', 'tiles', 'filters', 'first_release', 'last_release', 'observed_min',
           'observed_max', 'ra', 'dec', 'previews', 'thumbs']


def table(df, show_img):
    """One row per card (program): details and up to THUMBS tile ids (obs_id, ';'-separated) for the previews.
    previews: 1 when MAST serves them. -> DataFrame (COLUMNS), empty when nothing was released."""
    f = lambda t: f'{t:%Y-%m-%d %H:%M}'
    rows = [dict(proposal_id=g['prop'], title=g['title'], pi=g['pi'], calib=int(g['calib']), tiles=g['n'],
                 filters=';'.join(g['filters']), first_release=f(g['first_release']), last_release=f(g['release']),
                 observed_min=f(g['observed'][0]), observed_max=f(g['observed'][1]),
                 ra='' if np.isnan(g['ra']) else f"{g['ra']:.5f}", dec='' if np.isnan(g['dec']) else f"{g['dec']:.5f}",
                 previews=int(show_img), thumbs=';'.join(g['thumbs']))
            for g in (groups(df) if len(df) else [])]
    return pd.DataFrame(rows, columns=COLUMNS)


def read_state():
    try:
        with open(STATE) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def write_state(s):
    os.makedirs(os.path.dirname(STATE), exist_ok=True)
    with open(STATE, 'w') as f:
        json.dump(s, f, indent=1)


def git(*args):
    return subprocess.run(['git', '-C', REPO, *args], capture_output=True, text=True)


def push():
    rel = os.path.relpath(CSV, REPO)
    git('add', rel)
    r = git('commit', '-m', 'auto update roman csv', '--', rel)
    if r.returncode and 'nothing to commit' not in r.stdout:
        log(f'commit failed: {r.stdout} {r.stderr}')
        return False
    for _ in range(3):
        git('pull', '--rebase', '--autostash', '-q')
        r = git('push', '-q')
        if r.returncode == 0:
            log('pushed')
            return True
    log(f'push failed: {r.stderr}')
    return False


def announce(df):
    """One post on the JWST bot accounts with the first science preview. -> list of results."""
    gs = groups(df)
    g = next((x for x in gs if not x['calib']), gs[0])
    img = urllib.request.urlopen(preview_url(g['thumbs'][len(g['thumbs']) // 2]), timeout=120).read()
    text = '\U0001F52D New page: the latest #RomanSpaceTelescope data in MAST, with previews, updated as data arrive. ' \
           'Credit: NASA, STScI.\n'
    alt = f"Preview of a Roman WFI level-3 tile from program {g['prop']}: {g['title']}"
    res = []
    try:
        from atproto import Client, client_utils
        c = Client()
        c.login(os.environ['Bluehandle'], os.environ['Blueword'])
        tb = client_utils.TextBuilder().text(text).link(URL, URL)
        p = c.send_image(text=tb, image=img, image_alt=alt)
        res.append(f"https://bsky.app/profile/{c.me.handle}/post/{p.uri.split('/')[-1]}")
    except Exception as e:
        res.append(f'bluesky failed: {e}')
    try:
        from mastodon import Mastodon
        m = Mastodon(access_token=os.environ['MOAuth'], api_base_url='https://mas.to/')
        media = m.media_post(io.BytesIO(img), mime_type='image/png', description=alt)
        res.append(m.status_post(text + URL, media_ids=[media['id']])['url'])
    except Exception as e:
        res.append(f'mastodon failed: {e}')
    return res


def uninstall():
    cur = subprocess.run(['crontab', '-l'], capture_output=True, text=True).stdout
    new = ''.join(l + '\n' for l in cur.splitlines() if 'roman_watch' not in l)
    subprocess.run(['crontab', '-'], input=new, text=True)
    log('removed from crontab')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry', action='store_true', help='write the page only: no push, no post')
    ap.add_argument('--no-post', action='store_true')
    ap.add_argument('--since', default=BASELINE)
    a = ap.parse_args()
    state = read_state()
    first = state.get('first_post')
    if first and dt.datetime.utcnow() - dt.datetime.fromisoformat(first) > dt.timedelta(hours=UPDATE_HOURS):
        log(f'{UPDATE_HOURS} h since the announcement: done')
        if not a.dry:
            uninstall()
        return
    df = query(a.since)
    ok = bool(len(df)) and downloadable(df.sort_values('release').obs_id.iloc[-1])
    log(f'{len(df)} new tiles, previews downloadable: {ok}')
    text = table(df, ok).to_csv(index=False)
    digest = hashlib.sha1(text.encode()).hexdigest()
    if a.dry or digest != state.get('digest'):
        with open(CSV, 'w') as f:
            f.write(text)
        log(f'csv written ({CSV})')
        if not a.dry and push():
            state['digest'] = digest
            write_state(state)
    if ok and not first and not a.dry and not a.no_post and state.get('digest') == digest:
        res = announce(df)
        log(f'announced: {res}')
        if any(r.startswith('http') for r in res):
            state.update(first_post=dt.datetime.utcnow().isoformat(timespec='seconds'), posts=res)
            write_state(state)


if __name__ == '__main__':
    main()
