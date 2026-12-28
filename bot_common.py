"""What the bots (JWST, Hubble, Roman, Euclid) share: the layout of a post, and the reply with circles around the known objects.

    🤖 #JWST 🔭 NGC-1365
    53.401 -36.140
    RGB filters: f444w, f300m, f150w. Program 9246, PI Lu, Anan.
    Credit: NASA, ESA, CSA, STScI.
    More on the news page.
"""
import io
import re

import numpy as np

LIMIT = 300  # Bluesky, characters
NEWS = 'More on the news page.'  # "news page" becomes a link
CIRCLE_SIDE = 1000  # pixels of the picture with the circles
WIDEST = 16  # a circle this many times wider than the picture is not shown, only a cross at its center
MISSING = 0.33  # more than this part of a circle outside the picture: a wider view, on the Digitized Sky Survey


# ---------- text ----------
def head(tag, name, ra, dec):
    """The first two lines; the coordinates (degrees) are numbers only, on their own line, for copying."""
    return f'\U0001F916 #{tag} \U0001F52D {name}\n{float(ra):.3f} {float(dec):.3f}'


def filters_line(filters, program='', pi=''):
    filters = list(dict.fromkeys(filters))
    text = f"{'RGB filters' if len(filters) > 1 else 'Filter'}: {', '.join(filters)}."
    if str(program):
        text += f" Program {str(program).lstrip('0')}" + (f', PI {pi}' if str(pi) not in ('', 'nan') else '') + '.'
    return text


def post_text(tag, target, ra, dec, filters, program, pi, credit, extra=(), limit=LIMIT):
    """extra: names of objects in the picture, as many as fit"""
    extra = list(extra)
    for n in range(len(extra), -1, -1):
        name = target + (f" with {', '.join(extra[:n])}{' and more' if n < len(extra) else ''}" if n else '')
        text = '\n'.join([head(tag, name, ra, dec), filters_line(filters, program, pi), credit, NEWS])
        if len(text) <= limit:
            break
    return text


# ---------- circles ----------
def sizes_of(objs, ra, dec, rad):
    """objs: DataFrame with label and ids (hst_bot.named_objects) -> major axis in arcmin of each (OpenNGC, else LEDA), nan if unknown"""
    import catalogs
    from hst_bot import norm
    try:
        cat = catalogs.nearby(ra, dec, rad)
    except Exception as e:
        print(f'sizes: {e}')
        return [np.nan] * len(objs)
    size = {}
    for ids, s in zip(cat['ids'], cat['size']):
        try:
            s = float(s)
        except ValueError:  # '' in OpenNGC
            continue
        if s > 0:
            for i in ids:
                size.setdefault(norm(i), s)
    return [next((size[k] for k in (norm(lab), *sorted(ids)) if k in size), np.nan) for lab, ids in zip(objs['label'], objs['ids'])]


def font(size):
    from PIL import ImageFont
    try:
        from matplotlib import font_manager
        return ImageFont.truetype(font_manager.findfont('DejaVu Sans'), size)
    except ImportError:
        return ImageFont.load_default(size)


def project(img, data, to_pix, frame, side=CIRCLE_SIDE):
    """img: uint8 RGB, first row at the bottom; data: where it is not empty; to_pix: ra, dec -> x, y in img; frame: WCS of the square, north up picture
    -> that picture, first row at the bottom, and where it has data"""
    from scipy import ndimage
    yy, xx = np.mgrid[:side, :side]
    x, y = to_pix(*frame.pixel_to_world_values(xx.ravel(), yy.ravel()))
    x, y = np.asarray(x, float).reshape(side, side), np.asarray(y, float).reshape(side, side)
    f = max(int(np.hypot(x[0, 1] - x[0, 0], y[0, 1] - y[0, 0])), 1)  # much smaller than img: means of f x f pixels
    ny, nx = img.shape[0] // f, img.shape[1] // f
    a = img[:ny * f, :nx * f].reshape(ny, f, nx, f, 3).mean((1, 3))
    xy = [np.nan_to_num((v + 0.5) / f - 0.5, nan=-9) for v in (y, x)]
    out = np.stack([ndimage.map_coordinates(a[..., c], xy, order=1, cval=0) for c in range(3)], -1)
    data = ndimage.map_coordinates(data[:ny * f, :nx * f].reshape(ny, f, nx, f).mean((1, 3)), xy, order=1, cval=0) > 0.5
    return np.where(data[..., None], np.clip(np.round(out), 0, 255), 0).astype(np.uint8), data


def dss(ra, dec, rad, side=CIRCLE_SIDE):
    """The red plate of the Digitized Sky Survey 2 around a position, side x side pixels, in grey on a black sky"""
    import os
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'docs'))
    import color_lab as cl
    url = re.sub(r'(width|height)=\d+', rf'\1={side}', cl.euclid_url('DSS2_red.fits', [ra, dec, rad])[0])
    a = np.asarray(cl._fetch_dss('DSS2_red.fits', url)[0], float)
    from scipy import ndimage
    a = ndimage.gaussian_filter(np.where(np.isfinite(a), a, np.nanmedian(a)), max(1.0, 0.8 * side / (rad * 7200)))  # the grain of the plates (1 arcsec pixels), not more: stars stay points
    q = 8  # the sky of each part (plates differ, and have gradients): the darker third of 64 x 64 pixel blocks, smoothed
    sky = ndimage.percentile_filter(a[::q, ::q], 33, size=max(3, side // (8 * q)))
    a = a - ndimage.zoom(ndimage.uniform_filter(sky, 3), side / sky.shape[0], order=1)[:side, :side]
    p5, p25 = np.percentile(a, [5, 25])  # the noise from the darker half: a galaxy may fill the rest
    noise = max((p25 - p5) / 0.97, 1e-6)
    black = p25 + (0.67 + 2.5) * noise
    x = np.clip((a - black) / max(np.percentile(a, 99.7) - black, noise), 0, None)
    return np.clip(np.arcsinh(x * 8) / np.arcsinh(8) * 255, 0, 255).astype(np.uint8)


def draw(img, marks):
    """img: uint8 RGB, first row at the bottom. marks: (name, x, y, radius) in its pixels, y up; radius None: only a cross -> jpg"""
    from PIL import Image, ImageDraw
    im = Image.fromarray(np.ascontiguousarray(img[::-1]))
    d, f, boxes = ImageDraw.Draw(im), font(24), []
    for name, x, y, rad in marks:
        y = im.height - 1 - y
        for w, color in ((5, 'black'), (2, 'cyan')):
            if rad is None:
                d.line([x - 14, y, x + 14, y], fill=color, width=w)
                d.line([x, y - 14, x, y + 14], fill=color, width=w)
            else:
                d.ellipse([x - rad - w // 2, y - rad - w // 2, x + rad + w // 2, y + rad + w // 2], outline=color, width=w)
        a, _, e, _ = d.textbbox((0, 0), name, font=f, stroke_width=2)
        r, tx = 14 if rad is None else rad, min(max(x - (e - a) / 2, 4), im.width - (e - a) - 6)
        free = [q for q in (y - r - 34, y + r + 6) if 4 < q < im.height - 34]  # above the circle, or below it
        clear = [q for q in free if not any(tx < bx + bw and bx < tx + e - a and abs(q - by) < 30 for bx, by, bw in boxes)]
        ty = min(max((clear or free or [y - 12])[0], 4), im.height - 34)
        boxes.append((tx, ty, e - a))
        d.text((tx, ty), name, font=f, fill='cyan', stroke_width=2, stroke_fill='black')
    buf = io.BytesIO()
    im.save(buf, 'JPEG', quality=92)
    return buf.getvalue()


def twin(m, marks):
    """A LEDA entry of a galaxy that is there by its better name: about the same place and size (or no size)"""
    return m[0].startswith(('LEDA', 'PGC')) and any(not o[0].startswith(('LEDA', 'PGC')) and o[4] > 0 and np.hypot(m[1] - o[1], m[2] - o[2]) < 0.15 * o[4]
                                                    and (not m[4] or 0.6 < m[4] / o[4] < 1.6) for o in marks)


def circles(img, labels, to_pix, to_sky):
    """The reply with the circles: the picture as posted, smaller (Euclid and Roman are north up, HST and JWST in the camera's orientation), with the
    Digitized Sky Survey in grey in its gaps when much of it (MISSING) is empty. When much of a circle is outside the bot's picture, a wider square
    view with north up, with the Survey around the picture.
    img: uint8 RGB, first row at the bottom; labels: DataFrame label, ids, ra, dec; to_pix, to_sky: ra, dec <-> x, y in img
    -> dict data, size, text, alt; None without objects"""
    if not len(labels):
        return None
    try:
        return _circles(img, labels, to_pix, to_sky)
    except Exception as e:  # the picture is posted without them
        print(f'circles failed: {e!r}')
        return None


def _north(to_pix, to_sky, x, y):
    """Angle (degrees) of north in the picture from straight up, counterclockwise, at pixel x, y"""
    ra, dec = (float(v) for v in to_sky(x, y))
    nx, ny = (float(v) for v in to_pix(ra, dec + 10 / 3600))
    return float(np.degrees(np.arctan2(-(nx - x), ny - y)))


def _circles_as_is(img, data, marks, fit, to_pix, to_sky):
    h, w = img.shape[:2]
    f = max(1, int(np.ceil(max(h, w) / CIRCLE_SIDE)))  # means of f x f pixels
    ny, nx = h // f, w // f
    out = img[:ny * f, :nx * f].reshape(ny, f, nx, f, 3).mean((1, 3))
    ok = data[:ny * f, :nx * f].reshape(ny, f, nx, f).mean((1, 3)) > 0.5
    out = np.where(ok[..., None], np.clip(np.round(out), 0, 255), 0).astype(np.uint8)
    cx, cy = (w - 1) / 2, (h - 1) / 2
    ra, dec = (float(v) for v in to_sky(cx, cy))
    px, py = (float(v) for v in to_pix(ra, dec + 60 / 3600))
    arcsec = 60 / np.hypot(px - cx, py - cy) * f  # per pixel of out
    grey = False
    if (~ok).mean() > MISSING:  # wide gaps (separate tiles, turned corners): the sky survey there, on the picture's grid
        try:
            from scipy import ndimage
            yy, xx = np.mgrid[:ny, :nx]
            sra, sdec = to_sky((xx.ravel() + 0.5) * f - 0.5, (yy.ravel() + 0.5) * f - 0.5)
            half = float(np.hypot(nx, ny)) / 2 * arcsec
            side = min(CIRCLE_SIDE, max(nx, ny) * 3 // 2)
            frame = _wcs(ra, dec, 2 * half / side, side)
            fx, fy = frame.world_to_pixel_values(np.asarray(sra, float), np.asarray(sdec, float))
            sky = ndimage.map_coordinates(dss(ra, dec, half / 3600, side).astype(float), [np.nan_to_num(fy, nan=-9), np.nan_to_num(fx, nan=-9)], order=1, cval=0)
            out = np.where(ok[..., None], out, np.clip(np.round(sky.reshape(ny, nx)), 0, 255)[..., None]).astype(np.uint8)
            grey = True
        except Exception as e:
            print(f'DSS2 failed: {e!r}')
    pts = [to_pix(*m[5]) for m in marks]
    jpg = draw(out, [(m[0], (float(x) + 0.5) / f - 0.5, (float(y) + 0.5) / f - 0.5, None if m not in fit else max(m[4] / arcsec, 8) if m[4] else 14)
                     for m, (x, y) in zip(marks, pts)])
    names = ', '.join(m[0] + (f' {m[3]:g}′' if m[3] > 0 else '') for m in marks)
    known = any(m[3] > 0 for m in marks)
    up = abs(_north(to_pix, to_sky, cx, cy)) < 2
    text = f"{'Circles' if len(marks) > 1 else 'Circle'}: position{' and size' if known else ''} in the catalogs ({names})." + (' North is up.' if up else '') + \
        ('\nGrey: Digitized Sky Survey 2 (STScI/AURA, Palomar/Caltech, UKSTU/AAO), by CDS.' if grey else '')
    return {'data': jpg, 'size': (nx, ny), 'text': text,
            'alt': f'The same picture, smaller{", with a grey picture of the sky in its gaps" if grey else ""}, with {names} marked by circles.'}


def _wcs(ra, dec, scale, side):
    from astropy.wcs import WCS
    w = WCS(naxis=2)
    w.wcs.ctype, w.wcs.crval, w.wcs.cdelt = ['RA---TAN', 'DEC--TAN'], [ra, dec], [-scale / 3600, scale / 3600]
    w.wcs.crpix = [side / 2 + 0.5] * 2
    return w


def missing(data, to_pix, plane, x, y, rad):
    """The part of a circle's area that is outside the picture or its data. x, y, rad: arcsec in plane"""
    if not rad:
        return 0.0
    v, u = np.mgrid[-1:1:201j, -1:1:201j]
    u, v = u[u ** 2 + v ** 2 <= 1], v[u ** 2 + v ** 2 <= 1]
    px, py = to_pix(*plane.pixel_to_world_values(x + rad * u, y + rad * v))
    px, py = (np.nan_to_num(np.asarray(v, float), nan=-9).round().astype(int) for v in (px, py))
    ok = (px >= 0) & (px < data.shape[1]) & (py >= 0) & (py < data.shape[0])
    ok[ok] = data[py[ok], px[ok]]
    return float(1 - ok.mean())


def _circles(img, labels, to_pix, to_sky):
    h, w = img.shape[:2]
    ra, dec = (float(v) for v in to_sky((w - 1) / 2, (h - 1) / 2))
    plane = _wcs(ra, dec, 1, 0)  # arcsec from the middle of the picture, x to the west, y to the north
    ys, xs = np.nonzero(img[::8, ::8].max(-1) > 0)
    px, py = (np.asarray(v, float) for v in plane.world_to_pixel_values(*to_sky(xs * 8.0, ys * 8.0)))
    x0, x1, y0, y1 = px.min(), px.max(), py.min(), py.max()  # of the picture
    pic = max(x1 - x0, y1 - y0)
    lx, ly = (np.asarray(v, float) for v in plane.world_to_pixel_values(labels['ra'].values.astype(float), labels['dec'].values.astype(float)))
    sizes = sizes_of(labels, ra, dec, float(np.hypot(px, py).max()) / 3600)
    marks = [(lab, x, y, s, s * 30 if s > 0 else 0, (float(a), float(d))) for lab, x, y, s, a, d in
             zip(labels['label'], lx, ly, sizes, labels['ra'].values, labels['dec'].values)]
    marks = [m for m in marks if not twin(m, marks)]
    fit = [m for m in marks if 2 * m[4] < WIDEST * pic]
    from scipy import ndimage
    data = ndimage.grey_closing(np.pad(img.max(-1), 15), 15)[15:-15, 15:-15] > 0  # black pixels of the sky are not missing
    out_of = [missing(data, to_pix, plane, x, y, r) for _, x, y, _, r, _ in fit]
    print('of each circle outside the picture:', ', '.join(f'{m[0]} {v:.0%}' for m, v in zip(fit, out_of)))
    wide = any(v > MISSING for v in out_of)
    if wide:  # all circles and the picture, and room for a name
        x0, x1 = min(x0, *(m[1] - m[4] for m in fit)), max(x1, *(m[1] + m[4] for m in fit))
        y0, y1 = min(y0, *(m[2] - m[4] for m in fit)), max(y1, *(m[2] + m[4] for m in fit))
    if not wide:  # the picture as posted (HST, JWST: the camera's orientation), smaller, with the circles
        return _circles_as_is(img, data, marks, fit, to_pix, to_sky)
    side = CIRCLE_SIDE
    width = max(x1 - x0, y1 - y0) * 1.12
    mra, mdec = (float(v) for v in plane.pixel_to_world_values((x0 + x1) / 2, (y0 + y1) / 2))
    frame = _wcs(mra, mdec, width / side, side)
    out, data = project(img, data, to_pix, frame)
    grey = False
    if wide:
        try:
            out = np.where(data[..., None], out, dss(mra, mdec, width / 7200)[..., None]).astype(np.uint8)
            grey = True
        except Exception as e:
            print(f'DSS2 failed: {e!r}')
    fx, fy = frame.world_to_pixel_values(*plane.pixel_to_world_values([m[1] for m in marks], [m[2] for m in marks]))
    jpg = draw(out, [(m[0], float(x), float(y), None if m not in fit else max(m[4] * side / width, 8) if m[4] else 14) for m, x, y in zip(marks, fx, fy)])
    names = ', '.join(name + (f' {s:g}′' if s > 0 else '') for name, _, _, s, *_ in marks)
    known = any(m[3] > 0 for m in marks)
    text = f"{'Circles' if len(marks) > 1 else 'Circle'}: position{' and size' if known else ''} in the catalogs ({names}). North is up." + \
        ('\nGrey: Digitized Sky Survey 2 (STScI/AURA, Palomar/Caltech, UKSTU/AAO), by CDS.' if grey else '')
    return {'data': jpg, 'size': (side, side), 'text': text, 'alt': f'The same picture, smaller, north up{", on a wider grey picture of the sky" if grey else ""}, with {names} marked by circles.'}


def reply(client, post, c):
    """Posts circles() under a post (uri and cid, as send_image returns them)"""
    from atproto import models
    ref = models.create_strong_ref(post)
    return client.send_image(text=c['text'], image=c['data'], image_alt=c['alt'], reply_to=models.AppBskyFeedPost.ReplyRef(parent=ref, root=ref),
                             image_aspect_ratio=models.AppBskyEmbedDefs.AspectRatio(width=c['size'][0], height=c['size'][1]))
