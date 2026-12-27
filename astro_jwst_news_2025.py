'''
The code creates a web page to view the latest JWST images
https://yuval-harpaz.github.io/astro/news_by_date.html
@Author: Yuval Harpaz
'''
# requires pandas as well, no need to import
import astropy
import matplotlib.pyplot as plt
from astroquery.mast import Observations
import numpy as np
from skimage.transform import resize
import os
from astro_list_ngc import social, credits
from astro_utils import resize_to_under_2mb
import pandas as pd
import sys
# n days to look back for new releases
n = 7
print(f'reading {n} days')
end_time = astropy.time.Time.now().mjd
start_time = end_time - n
## Query MAST database for level 3 JWST images
args = {'obs_collection': "JWST",
        'calib_level': 3,
        'dataRights': 'public',
        # 'intentType': 'science',
        'dataproduct_type': "image"}

# search images by observation date and by release date
# MAST sometimes fails one of the queries, keep going with whichever works
def query_df(**kwargs):
    try:
        return Observations.query_criteria(**kwargs, **args).to_pandas()
    except Exception as e:
        print(f'MAST query {list(kwargs)} failed: {e}')
        return pd.DataFrame()

df_release = query_df(t_obs_release=[start_time, end_time])
df_min = query_df(t_min=[start_time, end_time])
if len(df_min) == 0 and len(df_release) == 0:
    print('no new images (or MAST queries failed), nothing to update')
    sys.exit(0)
if len(df_min) == 0:
    table = df_release
elif len(df_release) == 0:
    table = df_min
else:
    table = df_min.merge(df_release, how='outer')
instrument = table['instrument_name'].str.lower().values
inst_ok = [ (('nircam' in x) | ('miri' in x) | ('niriss' in x)) for x in instrument]
table = table[inst_ok]
# Rewrite the web page if there's any data from the last 14 days. Set titles to show description when
# hover over images
if len(table) == 0:
    print('no new NIRCam / MIRI / NIRISS images, nothing to update')
    sys.exit(0)
# table = table.to_pandas()
table = table.sort_values('t_obs_release', ascending=False, ignore_index=True)
calibration = np.asarray((table['obs_title'].str.contains("alibration")) | (table['intentType'] != 'science'))
cred = credits()
science = table[~calibration]
# science = tbl.copy()
##
url = 'https://yuval-harpaz.github.io/astro/jwst_latest_release.html'
mast_url = 'https://mast.stsci.edu/portal/Download/file/'
keep = ['obsid', 'proposal_id', 'proposal_pi', 'target_name', 'instrument_name', 'obs_title', 'jpegURL', 'dataURL', 't_max', 't_obs_release']
latest = pd.DataFrame(columns=keep)

for col in keep:
    latest[col] = science[col]
latest = latest.reset_index(drop=True)
nanjpeg = np.where(latest['jpegURL'].isnull())[0]
if len(nanjpeg) > 0:
    for ii in nanjpeg:
        if '.fits' in str(latest['dataURL'][ii]):
            repurl = latest['dataURL'][ii].replace('.fits','.jpg')
        else:
            repurl = 'docs/broken.jpg'
        latest.at[ii, 'jpegURL'] = repurl

prev = pd.read_csv('docs/latest.csv')
previd = prev['obsid'].values
inew = []
for x in range(len(latest)):
    if int(latest['obsid'][x]) not in previd:
        inew.append(x)
# inew = [x for x in  if int(latest['obsid'][x]) not in previd]
if len(inew) > 0:
    new = latest.iloc[inew]
    new = new.reset_index(drop=True)
    for col in ['t_obs_release', 't_max']:
        for row in range(len(new)):
            new.at[row, col] = astropy.time.Time(new[col][row], format='mjd').utc.iso
    prev_new = pd.concat([prev, new])
    prev_new = prev_new.sort_values('t_obs_release', ignore_index=True, ascending=False)
    prev_new.to_csv('docs/latest.csv', index=False)
    print('saved new latest')
    print('new targets:', ', '.join(np.unique(new['target_name'])))  # no announcement: the color bot posts them
print('done news updates')
    # imgrs = resize_with_padding(img)
    # plt.imsave('tmprs.jpg', imgrs, cmap='gray')
    # size = os.path.getsize('tmp.jpg')
    # mb2 = 2*10**6  # mastodon allows 2MB
## create a list of download links
