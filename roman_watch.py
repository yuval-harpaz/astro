"""Watch list: which objects have Roman level-3 data, so that none is missed, also in fields that were announced before.

    python roman_watch.py          compares all the tiles with the list, writes docs/roman_found.csv (GitHub, after roman_news.py)
    python roman_watch.py --todo   prints the objects that have no picture yet

The list: NGC, IC and Messier objects (docs/openngc.csv; not the single stars) and docs/targets.csv: planetary nebulae, HH objects,
Wolf-Rayet stars with nebulae and those JWST looked at, galaxies from 1 arcmin.
status: '' no picture yet, 'posted', 'again' (posted with fewer than 3 filters, now there are 3), anything else is written by hand.
A match means that the position is in a tile; the tile can still be empty there."""
import datetime as dt
import os
import re
import sys

import numpy as np
import pandas as pd
import requests

import catalogs
import roman_news as rn

DOCS = os.path.join(rn.HERE, 'docs')
FOUND = os.path.join(DOCS, 'roman_found.csv')
TARGETS = os.path.join(DOCS, 'targets.csv')
HALF = rn.TILE_STEP * rn.PIXEL / 7200  # degrees, half the step between tiles
COLUMNS = ['name', 'kind', 'ra', 'dec', 'size', 'view', 'why', 'filters', 'programs', 'found', 'status']


def tiles():
    """Every tile position with its filters and programs, from the lists on Hugging Face"""
    import io
    from concurrent.futures import ThreadPoolExecutor
    idx = pd.read_csv(io.BytesIO(rn.hf_get('index.csv')), dtype=str, keep_default_na=False)
    idx = idx[idx['level'] == '3']
    with ThreadPoolExecutor(6) as ex:
        t = pd.concat(ex.map(lambda f: pd.read_csv(io.BytesIO(rn.hf_get(f)), usecols=['obs_id', 'ra', 'dec']), idx['file'].unique()), ignore_index=True)
    c = t['obs_id'].map(rn.cell_of)
    t = t[c.notna()].assign(filt=c.str[4], prog=t['obs_id'].str[1:6].str.lstrip('0')).dropna(subset=['ra', 'dec'])
    t['ra'], t['dec'] = t['ra'].round(3), t['dec'].round(3)
    return t.drop(columns='obs_id').drop_duplicates().reset_index(drop=True)


def wanted():
    o = catalogs.openngc()
    o = o[~o['otype'].isin(set(rn.NOT_NAMED)) | o['label'].str.match(r'M \d+$')]
    o = pd.DataFrame({'name': o['label'], 'kind': o['otype'], 'ra': o['ra'], 'dec': o['dec'], 'size': pd.to_numeric(o['size'], errors='coerce'), 'view': 0,
                      'why': np.where(o['label'].str.startswith('IC'), 'ic', np.where(o['label'].str.startswith('M '), 'messier', 'ngc'))})
    t = pd.read_csv(TARGETS)
    return pd.concat([o, t[~t['name'].isin(o['name'])][list(o.columns)]], ignore_index=True)


def matches(want, t):
    """want with the filters and programs of the tiles at each object; only those with data"""
    t = t.sort_values('dec')
    dec, ra, rows = t['dec'].to_numpy(), t['ra'].to_numpy(), []
    for r in want.itertuples():
        # the center in a tile; of the large Messier objects any part
        h = max(HALF, r.size / 180) if r.why == 'messier' and r.size > 10 else HALF
        a, b = np.searchsorted(dec, [r.dec - h, r.dec + h])
        near = t.iloc[a:b][np.abs((ra[a:b] - r.ra + 180) % 360 - 180) * np.cos(np.radians(r.dec)) < h]
        if len(near):
            rows.append({**r._asdict(), 'filters': ';'.join(sorted(near['filt'].unique())), 'programs': ';'.join(sorted(near['prog'].unique()))})
    return pd.DataFrame(rows).reindex(columns=COLUMNS).fillna({'filters': '', 'programs': '', 'found': '', 'status': ''})


def update(m, old, today):
    """Keeps the status and the date of the known ones; new filters of a posted picture that had fewer than 3: 'again'"""
    known = old.set_index('name')
    for i, r in m.iterrows():
        if r['name'] in known.index:
            k = known.loc[r['name']]
            m.at[i, 'found'], m.at[i, 'status'] = k['found'], k['status']
            if k['status'] == 'posted' and len(k['filters'].split(';')) < 3 <= len(r['filters'].split(';')):
                m.at[i, 'status'] = 'again'
        else:
            m.at[i, 'found'] = today
    return pd.concat([m, old[~old['name'].isin(m['name'])]], ignore_index=True)  # none disappears


def read_found():
    return pd.read_csv(FOUND, dtype=str, keep_default_na=False) if os.path.exists(FOUND) else pd.DataFrame(columns=COLUMNS)


def mosaic_texts():
    """What the bot wrote with its own mosaics of new fields: the objects named there have a picture. '' when Bluesky does not answer"""
    out, cursor = [], ''
    try:
        for _ in range(10):
            r = requests.get('https://public.api.bsky.app/xrpc/app.bsky.feed.getAuthorFeed', timeout=30,
                             params={'actor': rn.HANDLE, 'limit': 100, 'filter': 'posts_with_media', **({'cursor': cursor} if cursor else {})}).json()
            for x in r['feed']:
                p = x['post']
                if p['author']['handle'] == rn.HANDLE and p['record']['text'].startswith('🤖') or 'mosaic' in p['record']['text']:
                    out.append(p['record']['text'])
            cursor = r.get('cursor')
            if not cursor:
                break
    except Exception as e:
        print(f'posts not read: {e!r}')
    return '\n'.join(out)


def main():
    old = read_found()
    if '--todo' in sys.argv:
        print(old[old['status'].isin(['', 'again'])].drop(columns=['view', 'found']).to_string(index=False))
        return
    m = matches(wanted(), tiles())
    m['size'] = m['size'].map(lambda v: '' if pd.isna(v) else f'{v:g}')
    lg = rn.read_log()  # the objects of the pictures of older data are listed there
    posted = {re.sub(r' \(.*', '', x) for s in lg['objects'] for x in s.split(';') if x}
    m = update(m.astype(str), old, dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%d'))
    texts = mosaic_texts()
    posted |= {n for n in m['name'] if re.match(r'(NGC|IC|M) \d', n) and re.search(rf'\b{re.escape(n)}(?![\dA-Z])', texts)}
    # posts say 'HH 502' for the 'HH 502 star' of the list, and 'PN 021.9-00.8' for '021.9-00.8'
    posted |= {n for n in m['name'] if (re.match(r'HH \d+(?= ?(star|jet))', n) or [''])[0] in posted or f'PN {n}' in posted}
    m.loc[m['name'].isin(posted) & (m['status'] == ''), 'status'] = 'posted'
    m.to_csv(FOUND, index=False)
    new = m[~m['name'].isin(old['name'])]
    print(f"{len(m)} objects with Roman data, {len(new)} new, {(m['status'] == '').sum()} without a picture")
    if len(old) and len(new):
        print('new: ' + ', '.join(new['name']))


if __name__ == '__main__':
    main()
