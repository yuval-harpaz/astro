"""Scores of the bots' Bluesky posts, for docs/leaderboard.html.

points = likes + 5 x (reposts + quotes) + likes on the quote posts + replies; shares by our own accounts give 0
(likes that other people give to our own quotes do count). Replies of the bots themselves (circles, fixes) don't count,
those of yuvharpaz do: they mark significant pictures.

Everything is read from Bluesky's public API, no password. The scores are one gzipped json file on Hugging Face
(dataset yuvharpaz/bot-scores, token HF_ROMAN), not in git.

python bot_scores.py               posts of the last 40 days, older ones keep their last score
python bot_scores.py --full        all posts (also drops deleted ones)
python bot_scores.py --upload      also upload to Hugging Face
python bot_scores.py --serve       show the page with the local scores: http://localhost:8017/leaderboard.html
"""
import argparse
import gzip
import http.server
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

API = 'https://public.api.bsky.app/xrpc/'
BOTS = {'jwst': 'astrobotjwst.bsky.social', 'hst': 'astrobothst.bsky.social',
        'roman': 'astrobotroman.bsky.social', 'euclid': 'astroboteuclid.bsky.social'}
OWN = set(BOTS.values()) | {'yuvharpaz.bsky.social'}
SHARE = 5
RECENT_DAYS = 40
WORKERS = 4
HF_REPO = 'yuvharpaz/bot-scores'
FILE = 'leaderboard_scores.json.gz'
PNY = '/media/yuval/PNY'
OUT = os.path.join(PNY, 'leaderboard') if os.path.isdir(PNY) else os.path.join('data', 'tmp')
FIELDS = ['bot', 'id', 'time', 'title', 'image', 'likes', 'reposts', 'quotes', 'own', 'quote_likes', 'replies', 'bot_replies']


def get(method, **params):
    url = API + method + '?' + urllib.parse.urlencode({k: v for k, v in params.items() if v})
    for attempt in range(5):
        try:
            with urllib.request.urlopen(url, timeout=30) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if attempt == 4 or (e.code != 429 and e.code < 500):
                raise
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if attempt == 4:
                raise
        time.sleep(2 * 2 ** attempt)


def when(s):
    return datetime.fromisoformat(re.sub(r'(\.\d+)?(Z|[+-]\d\d:?\d\d)?$', '', s)).replace(tzinfo=timezone.utc)


def feed(handle, start, end=None):
    """Feed entries from `start` to `end` (datetimes), newest first. The cursor of Bluesky's feed is a time."""
    out, cursor = [], end.strftime('%Y-%m-%dT%H:%M:%SZ') if end else None
    while True:
        d = get('app.bsky.feed.getAuthorFeed', actor=handle, limit=100, cursor=cursor, filter='posts_with_replies')
        out += d['feed']
        cursor = d.get('cursor')
        if not cursor or when(cursor) < start:
            return out


def windows(start, now, days=60):
    """Split a long period into parts that can be read side by side."""
    out, end = [], None
    t = now
    while t > start:
        t0 = max(t - timedelta(days=days), start)
        out.append((t0, end))
        t = end = t0
    return out


def title_of(text):
    """The object name(s) out of the wordings the bots have used."""
    line = text.strip().split('\n')[0]
    for pattern in (r'🔭 data \((.+?)\)(?: with (.+?))?\. ',            # image processing for #JWST data (NAME) with LEDA 1.
                    r'data release for target names?: (.+?)\.?$',
                    r'images \((.+?)\)[,.] [Tt]ake',
                    r'data, target names?: (.+?)\.?$',
                    r'New #Roman data: (.+?)(?: at RA .*|, Dec .*|\. .*)?$',
                    r'(?:not new data \([^)]*\)|of #Roman data): (.+?)(?: at RA .*)?$',
                    r'#(?:JWST|Hubble|Euclid|Roman) 🔭 (.+?)(?:\. (?:RGB )?[Ff]ilters?:.*)?$',
                    r'^(.+?) by #Roman\b.*$'):
        m = re.search(pattern, line)
        if m:
            line = ' with '.join(x for x in m.groups() if x)
            break
    line = re.sub(r',(?=\S)', ', ', line.replace('🤖', '').strip())
    return line if len(line) <= 90 else line[:88].rsplit(' ', 1)[0].rstrip(',') + ' …'


def quote_info(uri):
    """(quotes by our own accounts, likes on all the quotes)"""
    own = likes = 0
    cursor = None
    while True:
        d = get('app.bsky.feed.getQuotes', uri=uri, limit=100, cursor=cursor)
        for q in d['posts']:
            own += q['author']['handle'] in OWN
            likes += q.get('likeCount', 0)
        cursor = d.get('cursor')
        if not cursor or not d['posts']:
            return own, likes


def collect(start, now):
    """Rows (dicts of FIELDS) of all the posts since start, and the did of each bot."""
    with ThreadPoolExecutor(WORKERS) as ex:
        dids = dict(zip(BOTS, ex.map(lambda h: get('app.bsky.actor.getProfile', actor=h)['did'], BOTS.values())))
        jobs = [(bot, h, a, b) for bot, h in BOTS.items() for a, b in windows(start, now)]
        feeds = list(ex.map(lambda j: feed(j[1], j[2], j[3]), jobs))
        own_feeds = list(ex.map(lambda w: feed('yuvharpaz.bsky.social', *w), windows(start, now)))
        own_reposts, bot_replies = {}, {}
        for entries in feeds + own_feeds:
            for x in entries:
                who = x.get('reason', {}).get('by', {}).get('handle')
                if who in OWN:
                    own_reposts.setdefault(x['post']['uri'], set()).add(who)
        for entries in feeds:
            for x in entries:
                p = x['post']
                if p['author']['handle'] in BOTS.values() and 'reply' in p['record']:
                    bot_replies.setdefault(p['record']['reply']['parent']['uri'], set()).add(p['uri'])
        rows, uris = {}, {}
        for (bot, handle, _, _), entries in zip(jobs, feeds):
            for x in entries:
                p = x['post']
                if 'reason' in x or p['author']['handle'] != handle or 'reply' in p['record']:
                    continue
                t = when(p['record']['createdAt'])
                embed = p.get('embed', {})
                images = embed.get('images') or embed.get('media', {}).get('images')
                if t < start or not images:  # greetings and link posts are not pictures
                    continue
                key = f"{bot}/{p['uri'].split('/')[-1]}"
                uris[key] = p['uri']
                rows[key] = dict(bot=bot, id=p['uri'].split('/')[-1], time=t.strftime('%Y-%m-%dT%H:%MZ'),
                                 title=title_of(p['record'].get('text', '')) or 'Untitled',
                                 image=images[0]['thumb'].split('/')[-1].split('@')[0],
                                 likes=p['likeCount'], reposts=p['repostCount'], quotes=p['quoteCount'],
                                 own=len(own_reposts.get(p['uri'], ())), quote_likes=0,
                                 replies=p['replyCount'], bot_replies=len(bot_replies.get(p['uri'], ())))
        quoted = [k for k, r in rows.items() if r['quotes']]
        for k, (own, likes) in zip(quoted, ex.map(lambda k: quote_info(uris[k]), quoted)):
            rows[k]['own'] += own
            rows[k]['quote_likes'] = likes
    return rows, dids


def points(r):
    return r['likes'] + SHARE * max(r['reposts'] + r['quotes'] - r['own'], 0) + r['quote_likes'] + max(r['replies'] - r['bot_replies'], 0)


def load(path):
    """The previous scores: from Hugging Face (as on GitHub), or the local file."""
    if os.path.isfile(path):
        b = open(path, 'rb').read()
    else:
        try:
            b = urllib.request.urlopen(f'https://huggingface.co/datasets/{HF_REPO}/resolve/main/{FILE}', timeout=60).read()
        except urllib.error.HTTPError as e:
            if e.code in (401, 404):  # not made yet
                return {}
            raise
    d = json.loads(gzip.decompress(b))
    return {f'{r[0]}/{r[1]}': dict(zip(d['fields'], r)) for r in d['posts']}


def upload(path):
    from huggingface_hub import HfApi
    api = HfApi(token=os.environ['HF_ROMAN'])
    api.create_repo(HF_REPO, repo_type='dataset', exist_ok=True)
    api.upload_file(path_or_fileobj=path, path_in_repo=FILE, repo_id=HF_REPO, repo_type='dataset', commit_message='update scores')


def serve(path, port=8017):
    docs = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'docs')

    class Handler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *a, **k):
            super().__init__(*a, directory=docs, **k)

        def translate_path(self, p):
            return path if p.split('?')[0] == '/' + FILE else super().translate_path(p)

    print(f'http://localhost:{port}/leaderboard.html (Ctrl+C to stop)', flush=True)
    http.server.ThreadingHTTPServer(('127.0.0.1', port), Handler).serve_forever()


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('--full', action='store_true')
    a.add_argument('--upload', action='store_true')
    a.add_argument('--serve', action='store_true')
    a = a.parse_args()
    path = os.path.join(OUT, FILE)
    if a.serve:
        return serve(path)
    now = datetime.now(timezone.utc)
    old = load(path)
    full = a.full or not old or any(f not in r for r in old.values() for f in FIELDS)  # a new field: count all again
    start = datetime(2024, 11, 1, tzinfo=timezone.utc) if full else now - timedelta(days=RECENT_DAYS)
    rows, dids = collect(start, now)
    if full and len(rows) < 0.8 * len(old):  # a bad answer must not wipe the scores
        raise SystemExit(f'only {len(rows)} posts found, {len(old)} before: scores not changed')
    if not full:
        limit = start.strftime('%Y-%m-%dT%H:%MZ')
        rows = {**{k: r for k, r in old.items() if r['time'] < limit}, **rows}
    data = dict(updated=now.strftime('%Y-%m-%dT%H:%MZ'), share=SHARE, fields=FIELDS,
                bots={b: dict(handle=h, did=dids[b]) for b, h in BOTS.items()},
                posts=[[r[f] for f in FIELDS] for r in sorted(rows.values(), key=lambda r: r['time'], reverse=True)])
    os.makedirs(OUT, exist_ok=True)
    with open(path + '.part', 'wb') as f:
        f.write(gzip.compress(json.dumps(data, ensure_ascii=False, separators=(',', ':')).encode()))
    os.replace(path + '.part', path)
    print(f'{len(rows)} posts, {os.path.getsize(path) // 1000} kB: {path}')
    for r in sorted(rows.values(), key=points, reverse=True)[:5]:
        print(points(r), r['bot'], r['title'])
    if a.upload:
        upload(path)
        print('uploaded to', HF_REPO)


if __name__ == '__main__':
    main()
