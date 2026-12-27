'''
Color images of new JWST data, posted by the bot: https://bsky.app/profile/astrobotjwst.bsky.social
Every run puts the new targets in a waiting line (docs/bot_color_queue.csv) and posts the oldest one, so the pace is that of
the workflow (color_bot.yml). Known objects are marked by circles in a reply. Posts are logged in docs/bot_color_posts.csv
    python astro_jwst_news_color.py            the next one of the line
    python astro_jwst_news_color.py --dry      only make its image and text (data/tmp), no post, no change of the lists
    python astro_jwst_news_color.py TARGET     choose a release of this target and post it now
@Author: Yuval Harpaz
'''
# requires pandas as well, no need to import
import re
import time
import astropy
import matplotlib.pyplot as plt
from astroquery.mast import Observations
import numpy as np
from skimage.transform import resize
import os
import sys

# from astro_utils import resize_to_under_2mb, download_fits_files, filt_num
from astro_utils import *
import pandas as pd
import requests
from astro_ngc_preview_2025 import post_image, blient
import bot_common as bc
# n days to look back for new releases
n = 7
print(f'reading {n} days')
end_time = astropy.time.Time.now().mjd
start_time = end_time - n
min_filters = 2
dry = '--dry' in sys.argv
target_arg = next((a for a in sys.argv[1:] if a != '--dry'), None)

## Query MAST database for level 3 JWST images
args = {'obs_collection': "JWST",
        'calib_level': 3,
        'dataRights': 'public',
        # 'intentType': 'science',
        'dataproduct_type': "image"}
if target_arg:
    args['target_name'] = target_arg

# search images by observation date and by release date
#try 5 times
if not target_arg:
    table_release = table_min = None
    for attempt in range(5):
        try:
            table_release = Observations.query_criteria(t_obs_release=[start_time, end_time], **args)
            break
        except Exception as e:
            print(f"Attempt {attempt+1} failed: {e}")
            time.sleep(1)
    for attempt in range(5):
        try:
            table_min = Observations.query_criteria(t_min=[start_time, end_time], **args)
            break
        except Exception as e:
            print(f"Attempt {attempt+1} failed: {e}")
            time.sleep(1)
    df_min = pd.DataFrame() if table_min is None else table_min.to_pandas()  # None: MAST failed
    df_release = pd.DataFrame() if table_release is None else table_release.to_pandas()
    if len(df_min) == 0:
        table = df_release
    elif len(df_release) == 0:
        table = df_min
    else:
        table = df_min.merge(df_release, how='outer')
else:
    for attempt in range(5):
        try:
            table = Observations.query_criteria(**args).to_pandas()
            break
        except Exception as e:
            print(f"Attempt {attempt+1} failed: {e}")
            time.sleep(1)
if len(table) == 0:
    print('no new images (or MAST failed)')
    science = pd.DataFrame(columns=['target_name', 'dataURL', 't_obs_release'])
else:
    table = table.sort_values('t_obs_release', ascending=False, ignore_index=True)
    calibration = np.asarray((table['obs_title'].str.contains("alibration")) | (table['intentType'] != 'science'))
    science = table[~calibration]
    science = science[~science['instrument_name'].str.contains("NIRSPEC")]
    science = science.reset_index(drop=True)
    for col in ['t_obs_release', 't_max']:
        for row in range(len(science)):
            science.at[row, col] = astropy.time.Time(science[col][row], format='mjd').utc.iso

if target_arg:
    from easygui import buttonbox, choicebox
    t_obs_release_all = np.array([t[:10] for t in science['t_obs_release'].values])
    times, n_times = np.unique(t_obs_release_all, return_counts=True)
    if len(times) == 0:
        raise Exception('no images for '+target_arg)
    if len(times) == 1:
        download = buttonbox(
            "Only one t_obs_release, "+times[0]+". Process?",
            title="Astro",
            choices=["y", "n"],
            default_choice="y"
        )
        if str(download) == 'y':
            tgt_date = times[0]
        else:
            print('n chosen, abort')
            sys.exit()
    else:
        text = "Selected one t_obs_release"
        title = "astro"
        tgt_date = choicebox(text, title, sorted(times))
        if not tgt_date:
            sys.exit()
    science = science[t_obs_release_all == tgt_date].reset_index(drop=True)

new_targets, n_targets = np.unique(science['target_name'].astype(str), return_counts=True)
if not os.path.isfile('docs/latest.csv'):
    os.chdir(os.environ['HOME']+'/astro')
    # raise Exception('am I in astro?')
if not os.path.exists('data/tmp'):
    os.makedirs('data/tmp')

POSTS, QUEUE = 'docs/bot_color_posts.csv', 'docs/bot_color_queue.csv'
QUEUE_COLUMNS = ['target_name', 'release', 'red', 'green', 'blue']
df = pd.read_csv(POSTS)
queue = pd.read_csv(QUEUE) if os.path.isfile(QUEUE) else pd.DataFrame(columns=QUEUE_COLUMNS)
seen = pd.concat([df, queue], ignore_index=True)  # posted or waiting
# ignore posts from more than 7 days
df_recent = seen[pd.to_datetime(seen['release']) > (pd.Timestamp.now() - pd.Timedelta(days=7))]

min_filt = np.zeros(len(new_targets))
max_filt = np.zeros(len(new_targets))
already = np.zeros(len(new_targets), bool)
for itarget in range(len(new_targets)):
    cand = new_targets[itarget]
    icand = np.where(df_recent['target_name'].values == cand)[0]
    if len(icand) > 0:  #compare filters of the current target to last occurance of same target
        icand = icand[-1]
        target_rows = np.where(science['target_name'].values == cand)[0]
        obs_filt = filt_num(science['dataURL'].values[target_rows])
        if min(obs_filt) >= filt_num([df_recent['blue'].values[icand]])[0] and \
           max(obs_filt) <= filt_num([df_recent['red'].values[icand]])[0]:
            already[itarget] = True

include = ~already & (n_targets >= min_filters) & (n_targets < 15)

if target_arg:
    # If target is already posted, ask whether to bypass
    for i in range(len(new_targets)):
        if already[i] and new_targets[i] == target_arg:
            bypass = input(f"Target {target_arg} already posted. Bypass? (y/n): ")
            if bypass.lower() == 'y':
                already[i] = False
    include = ~already

chosen_targets = new_targets[include]
deband = False
NEWS_URL = 'https://yuval-harpaz.github.io/astro/jwst_latest_release.html'
CREDIT = 'Credit: NASA, ESA, CSA, STScI.'
mast_url = 'https://mast.stsci.edu/portal/Download/file/JWST/product/'
TRIES = 3  # images that fail (download, processing) in one run, before it gives up


def find_new():
    """New images of the chosen targets -> list of [target, release, red, green or None, blue, all files]"""
    new = []
    for target in chosen_targets:
        files = science['dataURL'][science['target_name'] == target].values
        files = [x.replace('mast:JWST/product/', '') for x in files]
        files = np.array([x for x in files if 'niriss' not in x])
        max_t_release = max(science['t_obs_release'][science['target_name'] == target].values)
        crval = []
        for file in files:
            try:
                with fits.open(mast_url+file, use_fsspec=True) as hdul:
                    header = hdul[1].header
                    crval.append([header['CRVAL1'], header['CRVAL2']])
            except Exception as e:
                print(f"Error processing {file}: {e}")
                crval.append([np.nan, np.nan])
        label = cluster_coordinates(crval)
        if len(label) == 0:
            continue
        groups = [files[label == g] for g in range(max(label)+1)]
        for group_files in [g for g in groups if len(g) >= 2]:
            filt = filt_num(group_files)
            order = np.argsort(-filt)
            group_files = np.array(group_files)[order]
            filt = filt[order]
            if len(group_files) == 2:
                irgb = [0, 1]  # only 2 files; green will be averaged after loading
            else:
                igreen = np.argmin(np.abs(filt - (filt[0] + filt[-1])/2))
                irgb = [0, igreen, len(group_files)-1]
            if group_files[irgb[-1]] in seen['blue'].values and group_files[irgb[0]] in seen['red'].values:
                print(f"{target} file already used as blue:  {group_files[irgb[-1]]} (also red was used)")  # sometimes already fails to detect extra MIRI with no overlap
            else:
                new.append([target, max_t_release, group_files[irgb[0]], None if len(irgb) == 2 else group_files[irgb[1]],
                            group_files[irgb[-1]], list(group_files)])
    return new


def make_image(rgb_files):
    """rgb_files: 2 or 3 files, red first -> layers (first row at the bottom), header of the red image, its primary header"""
    for jj, fn in enumerate(rgb_files):
        # download red first
        if jj == 0:
            with fits.open(mast_url+fn, use_fsspec=True) as hdul:
                hdr0 = hdul[1].header
                img = hdul[1].data
                info = hdul[0].header
            img = hole_func_fill(img)
            if deband:
                img = deband_layer(img, func=np.percentile)
            img = resize_to_under_1mp(img)
            layers = np.zeros((img.shape[0], img.shape[1], 3))
        else:
            with fits.open(mast_url+fn, use_fsspec=True) as hdul:
                hdr = hdul[1].header
                img = hdul[1].data
            hdu = fits.ImageHDU()
            hdu.data = img
            hdu.header = hdr
            hdu.data = hole_func_fill(hdu.data)
            if deband:
                hdu.data = deband_layer(hdu.data, func=np.percentile)
            img, _ = reproject_interp(hdu, hdr0)
            img = transform.resize(img, [layers.shape[0], layers.shape[1]])
        # MIRI: subtract the low spatial frequency background (smooth washes), block size per filter
        pixscale = np.sqrt(np.abs(np.linalg.det(WCS(hdr0).pixel_scale_matrix))) * 3600 * hdr0['NAXIS1'] / layers.shape[1]
        block = miri_bg_block(fn, pixscale)
        if block:
            sky = np.where(img == 0, np.nan, img)  # zeros outside the footprint are not sky
            img = img - miri_background(sky, block, pixscale, hdr0['NAXIS1'] / layers.shape[1])[0]
        img = level_adjust(img, factor=2)
        layers[:, :, jj] = img
    if len(rgb_files) == 2:
        layers[:, :, 2] = layers[:, :, 1]  # move blue to channel 2
        layers[:, :, 1] = (layers[:, :, 0] + layers[:, :, 2]) / 2  # green = avg
    layers[np.isnan(layers)] = 0
    layers = grey_zeros(layers, replace=np.max)
    return layers, hdr0, info


def known_objects(target, layers, hdr0):
    """Named objects in the image -> (names for the text, circles for the reply or None), like the HST bot"""
    import hst_bot as hb
    ny, nx = layers.shape[:2]
    w, f = WCS(hdr0).celestial, hdr0['NAXIS1'] / nx  # image pixels per pixel of the (smaller) picture
    (ra, cra), (dec, cdec) = w.pixel_to_world_values([hdr0['NAXIS1'] / 2, 0], [hdr0['NAXIS2'] / 2, 0])
    rad = float(hb._sep(ra, dec, cra, cdec))
    objs = hb.named_objects(float(ra), float(dec), rad)
    if not len(objs):
        return [], None
    x, y = w.world_to_pixel_values(objs['ra'].values.astype(float), objs['dec'].values.astype(float))
    objs = objs.assign(x=(np.asarray(x) + 0.5) / f - 0.5, y=(np.asarray(y) + 0.5) / f - 0.5)
    ix, iy = np.nan_to_num(objs['x'], nan=-9).round().astype(int), np.nan_to_num(objs['y'], nan=-9).round().astype(int)
    inside = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
    inside[inside] = layers[iy[inside], ix[inside]].max(-1) > 0  # not in the empty corners
    objs = objs[inside].reset_index(drop=True)
    objs = hb.select_labels(objs, hb.resolve_target(target) if len(objs) > hb.MAX_LABELS else None)
    names = [n for n in objs['label'] if not n.startswith(hb.FAINT) and not hb.in_name(n, target)]
    picture = (np.clip(layers, 0, 1) * 255).astype(np.uint8)
    return names, bc.circles(picture, objs, lambda a, d: [(np.asarray(v) + 0.5) / f - 0.5 for v in w.world_to_pixel_values(a, d)],
                             lambda x, y: w.pixel_to_world_values((np.asarray(x) + 0.5) * f - 0.5, (np.asarray(y) + 0.5) * f - 0.5))


def save_lists(message):
    """Both lists go to GitHub after every post"""
    df.to_csv(POSTS, index=False)
    queue.to_csv(QUEUE, index=False)
    os.system(f'git add {POSTS} {QUEUE}')
    os.system(f'git commit -m "{message}"')
    os.system('git pull --rebase --autostash')
    os.system('git push')


def reply_circles(post, circles):
    """The circles, under the post on Bluesky and on Mastodon"""
    if 'bsky' in post:
        try:
            bc.reply(blient, post['bsky'], circles)
        except Exception as e:
            print(f'failed bluesky circles: {e}')
    if 'masto' in post:
        try:
            from astro_ngc_preview_2025 import masto
            media = masto.media_post('data/tmp/circle.jpg', 'image/jpeg', description=circles['alt'])
            masto.status_post(circles['text'], media_ids=media['id'], in_reply_to_id=post['masto']['id'])
        except Exception as e:
            print(f'failed mastodon circles: {e}')


def process(row):
    """Makes and posts one image. row: target, release, red, green, blue -> links of the posts, 'failed' without any"""
    target, _, red, green, blue = row
    rgb_files = [f for f in (red, green, blue) if isinstance(f, str) and f]
    try:
        layers, hdr0, info = make_image(rgb_files)
        plt.imsave('data/tmp/tmprs.jpg', layers, origin='lower', pil_kwargs={'quality': 95})
    except Exception as e:
        print(f'failed download or process color images for {target}: {e!r}')
        return 'failed'
    try:
        names, circles = known_objects(target, layers, hdr0)
    except Exception as e:
        print(f'known objects of {target}: {e!r}')
        names, circles = [], None
    filts = [re.findall(r'f\d{3,4}[a-z]*\d?', f.lower().replace('_i2d', ''))[-1] for f in rgb_files]
    txt = bc.post_text('JWST', target, hdr0['CRVAL1'], hdr0['CRVAL2'], filts, info['PROGRAM'], info['PI_NAME'], CREDIT, names)
    alt = f"JWST color image of {', '.join([target, *names])}, filters {', '.join(filts)}. Automatic processing."
    print(txt + (f"\nreply: {circles['text']}" if circles else ''))
    if circles:
        with open('data/tmp/circle.jpg', 'wb') as f:
            f.write(circles['data'])
    if dry:
        return 'dry'
    post = post_image(txt, 'data/tmp/tmprs.jpg', alt=alt, mastodon=True, bluesky=True, links={'news page': NEWS_URL})
    url = [post['masto']['url']] if 'masto' in post else []
    if 'bsky' in post:
        url.append('https://bsky.app/profile/astrobotjwst.bsky.social/post/' + post['bsky']['uri'].split('/')[-1])
    pending.append((post, circles))
    return ';'.join(url) or 'failed'


pending = []  # posts whose circles are not posted yet: after the lists are saved
new = find_new()
if target_arg:
    todo = [n[:5] for n in new]
else:
    for *row, files in new:  # more filters of an image that waits: the newer one instead
        queue = queue[~(queue['red'].isin(files) & queue['blue'].isin(files))]
        queue.loc[len(queue) and queue.index.max() + 1] = row
    queue = queue.sort_values('release', kind='stable').reset_index(drop=True)
    todo = queue[QUEUE_COLUMNS].values.tolist()
print(f'{len(new)} new, {len(todo)} waiting')
failures = 0
for row in todo:
    result = process(row)
    if dry:
        break
    df.loc[len(df)] = [*row, result]
    if not target_arg:
        queue = queue.iloc[1:]
    save_lists(f'added {row[0]} to color posts on the fly')
    for post, circles in pending:
        if circles:
            reply_circles(post, circles)
    pending.clear()
    print('done auto color processing for ' + row[0])
    failures += result == 'failed'
    if not target_arg and (result != 'failed' or failures == TRIES):
        break
