import json, math
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, map_coordinates, rotate

import render as R

DATA = Path(__file__).resolve().parent / "data"
R_EARTH = 6_371_000
REFRACTION = 0.13

CAM_LAT, CAM_LON, CAM_ALT = 46.690, 7.800, 1900.0
HEADING = 140.0
HFOV = 68.0
CUTS = (46_000.0, 14_500.0, 6_500.0, 1_500.0)
SS = 2
RAY = np.array([3.0e-6, 7.0e-6, 1.7e-5], np.float32)

SNOW = np.array([.88, .89, .9], np.float32)
ROCK = np.array([[.2, .195, .19], [.095, .095, .1], [.17, .135, .1]], np.float32)
FIR = np.array([.02, .034, .019], np.float32)
LARCH = np.array([.3, .17, .03], np.float32)
MEADOW = {"spring": (.085, .13, .04), "summer": (.07, .11, .033),
          "autumn": (.13, .105, .05), "winter": (.15, .13, .085)}


def _pix(lat, lon, meta):
    n = 2 ** meta["z"]
    x = (lon + 180) / 360 * n
    y = (1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * n
    return x * 256 - meta["px0"], y * 256 - meta["py0"]


@lru_cache(1)
def dem():
    meta = json.loads((DATA / "dem.json").read_text())
    h = np.asarray(Image.open(DATA / "dem.png"), np.float32) / meta["scale"]
    px = 40_075_016.686 * math.cos(math.radians(CAM_LAT)) / (256 * 2 ** meta["z"])
    return h, px, meta


def camera(W, Hh, horizon_y, view_w=None):
    h, px, meta = dem()
    cx, cy = _pix(CAM_LAT, CAM_LON, meta)
    f = ((view_w or W) / 2) / math.tan(math.radians(HFOV / 2))
    return dict(cx=cx, cy=cy, cz=CAM_ALT, f=f, W=W, H=Hh, yh=horizon_y, px=px)


def project(cam, alt, az):
    d = (az - HEADING + 540) % 360 - 180
    if abs(d) > 85:
        return (-1e4 if d < 0 else 1e4), cam["yh"]
    x = cam["W"] / 2 + cam["f"] * math.tan(math.radians(d))
    y = cam["yh"] - cam["f"] * math.tan(math.radians(alt)) / math.cos(math.radians(d))
    return x, y


def sun_vec(alt, az):
    a, e = math.radians(az), math.radians(alt)
    return np.array([math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e)], np.float32)


def shadows(h, px, alt, az):
    if alt <= 0.3:
        return np.zeros_like(h)
    to_sun = math.degrees(math.atan2(-math.cos(math.radians(az)), math.sin(math.radians(az))))
    ang = to_sun - 180.0
    hr = rotate(h, ang, reshape=True, order=1, mode="constant", cval=-1e4)
    valid = rotate(np.ones_like(h), ang, reshape=True, order=0, mode="constant", cval=0) > .5
    drop = px * math.tan(math.radians(alt))
    env = np.empty_like(hr)
    env[:, 0] = hr[:, 0]
    for j in range(1, hr.shape[1]):
        env[:, j] = np.maximum(hr[:, j], env[:, j - 1] - drop)
    soft = max(1.5, drop * .7)
    lit_r = np.clip(1 - (env - hr - 1.0) / soft, 0, 1).astype(np.float32)
    lit_r[~valid] = 1
    back = rotate(lit_r, -ang, reshape=True, order=1, mode="nearest")
    oy = (back.shape[0] - h.shape[0]) // 2
    ox = (back.shape[1] - h.shape[1]) // 2
    return back[oy:oy + h.shape[0], ox:ox + h.shape[1]]


def lp(a, s):
    k = max(1, int(s / 2.5))
    if k == 1:
        return gaussian_filter(a, s)
    H, W = a.shape
    lo = np.asarray(Image.fromarray(a, "F").resize((max(2, W // k), max(2, H // k)), Image.BOX))
    lo = gaussian_filter(lo, s / k)
    return np.asarray(Image.fromarray(lo, "F").resize((W, H), Image.BICUBIC))


@lru_cache(1)
def micro():
    rng = np.random.default_rng(17)
    t = gaussian_filter(rng.random((512, 512), dtype=np.float32), .9, mode="wrap")
    r = np.empty(t.size, np.float32)
    r[np.argsort(t, axis=None)] = np.linspace(0, 1, t.size, dtype=np.float32)
    return r.reshape(t.shape)


def dsts(d0, d1):
    out, d = [], d0
    while d < d1:
        out.append(d)
        d += min(max(d * .0018, 6.0), 14.0)
    return np.array(out)


def cast(cam, d0, d1):
    h, px, _ = dem()
    W, Hh, f, yh = cam["W"] * SS, cam["H"] * SS, cam["f"] * SS, cam["yh"] * SS
    cols = np.arange(W, dtype=np.float32) + .5
    delta = np.arctan((cols - W / 2) / f)
    az = np.radians(HEADING) + delta
    dx, dy, cosd = np.sin(az) / px, -np.cos(az) / px, np.cos(delta)
    ds = dsts(d0, d1)
    n = len(ds)
    M = np.full(W, Hh + 1.0, np.float32)
    Ms = np.empty((n, W), np.float32)
    Ys = np.empty((n, W), np.float32)
    for k, d in enumerate(ds):
        hk = map_coordinates(h, [cam["cy"] + dy * d, cam["cx"] + dx * d], order=1, mode="constant", cval=-1e4)
        heff = hk - d * d / (2 * R_EARTH) * (1 - REFRACTION)
        Ys[k] = yh - f * (heff - cam["cz"]) / (d * cosd)
        M = np.minimum(M, Ys[k])
        Ms[k] = M
    rows = np.arange(Hh, dtype=np.float32) + .5
    K = np.empty((Hh, W), np.int32)
    for c in range(W):
        K[:, c] = np.searchsorted(-Ms[:, c], -rows, side="left")
    hit = K < n
    k1 = np.clip(K, 1, n - 1)
    ci = np.broadcast_to(np.arange(W), (Hh, W))
    ya, yb = Ys[k1 - 1, ci], Ys[k1, ci]
    t = np.where(K > 0, np.clip((ya - rows[:, None]) / np.maximum(ya - yb, 1e-3), 0, 1), 1)
    dist = (ds[k1 - 1] + t * (ds[k1] - ds[k1 - 1])).astype(np.float32)
    return hit, cam["cx"] + dx[None, :] * dist, cam["cy"] + dy[None, :] * dist, dist, delta


def surface(sc, L, hc, px, lit, cam, x0, y0):
    H, W = hc.shape
    rng = np.random.default_rng(11)
    sm, lerp = R.smooth, R.lerp
    gy, gx = np.gradient(hc, px)
    nl = np.sqrt(gx * gx + gy * gy + 1)
    nx, ny, nz = -gx / nl, -gy / nl, 1 / nl
    slope = np.degrees(np.arccos(nz))
    ts = hc - lp(hc, 2.5)
    tl = hc - lp(hc, 14)
    tx = hc - lp(hc, 60)
    ao = (1 - np.clip(-ts / 14, 0, .3)) * (1 - np.clip(-tl / 220, 0, .4)) * (1 - np.clip(-tx / 1500, 0, .3))
    big = (R.fbm2(H, W, max(2, H // 160), max(2, W // 160), rng, 3) - .5) * 2
    mid = (R.fbm2(H, W, max(2, H // 24), max(2, W // 24), rng, 3) - .5) * 2
    fine = (R.fbm2(H, W, max(2, H // 3), max(2, W // 3), rng, 2) - .5) * 2

    w_ = sc.weather
    line = 600 + sc.snowline * 2600
    wd = float(np.clip((1900 - line) / 900, 0, 1))
    fr = float(np.clip(-w_.temp / 8, 0, 1)) * .5 + (.5 if w_.precip[0] == "snow" else 0)
    cov = sm((hc - line - 350 * ny + (big + mid * .5) * 260) / 220)
    thr = 43 + 9 * wd + 6 * fr - np.clip(ts * 1.6, -10, 9) + fine * 7
    ret = 1 - sm((slope - thr) / 13)
    ice = sm((hc - 2800 + mid * 130) / 160) * (1 - sm((slope - 50) / 12))
    snow = np.maximum(cov * ret, ice)

    st = (np.sin((hc + big * 260 + mid * 30) / 38) * .5 + np.sin((hc + big * 260) / 13 + 1.3) * .3
          + np.sin((hc + mid * 45) / 97) * .4)
    rk = lerp(ROCK[0], ROCK[1], sm(.5 + big * 1.4 + mid * .5)[..., None])
    rk = lerp(rk, ROCK[2], (sm(mid * 2 - .25) * .6)[..., None])
    rk = rk * (1 + st * .2 * sm((slope - 32) / 16) + fine * .22 + mid * .12)[..., None]
    rk = rk * (1 - .3 * sm((slope - 55) / 20))[..., None]
    mm = sm((2450 + big * 200 - hc) / 350) * (1 - sm((slope - 35) / 9))
    mead = np.array(MEADOW[sc.season], np.float32) * (1 + mid * .25 + fine * .2)[..., None]
    alb = lerp(rk, mead, mm[..., None])
    sa = SNOW * (1 + fine * .03)[..., None]
    alb = lerp(alb, sa, snow[..., None])

    tln = 1930 + 160 * ny + big * 120 + mid * 30
    fd = sm((tln - hc) / 170) * sm((hc - 575) / 40) * sm((slope - 7) / 9) * (1 - sm((slope - 41) / 9))
    fd = fd * sm((mid * 1.1 + big + .5) / .35) * (1 - .85 * sm((-ts - 3) / 5) * sm((slope - 24) / 8))
    tree = FIR * (1 + fine * .3 + mid * .2)[..., None]
    if sc.season == "autumn" and sc.now.month >= 10:
        la = sm((hc - 1450) / 250) * sm(fine * 3 + .2)
        tree = lerp(tree, LARCH * np.ones_like(tree), la[..., None])
    tree = lerp(tree, sa, (snow * (.16 + .5 * fr))[..., None])

    water = gaussian_filter(((hc < 570) & (slope < 2.5)).astype(np.float32), .7)

    sv = sun_vec(max(sc.sun_alt, .5), sc.sun_az)
    ndl = nx * sv[0] + ny * sv[1] + nz * sv[2]
    lam = np.clip(ndl, 0, 1) * lit
    vis = (.3 + .7 * nz * nz) * ao
    E = lam[..., None] * L.sun + vis[..., None] * L.sky
    if sc.moon_alt > 0 and sc.sun_alt < -6:
        mv = sun_vec(sc.moon_alt, sc.moon_az)
        ml = np.clip(nx * mv[0] + ny * mv[1] + nz * mv[2], 0, 1) * sc.moon_frac * .012 * (1 - L.cloud * .8)
        E = E + ml[..., None] * np.array([.6, .72, 1.0], np.float32)
    bl = lp((alb @ R.LUMA) * lam, 22)
    E = E + (bl * .3 * (1 - .4 * nz))[..., None] * L.sun
    cg = alb * E

    X = (cam["cx"] - x0 - np.arange(W, dtype=np.float32))[None, :] * px
    Y = (cam["cy"] - y0 - np.arange(H, dtype=np.float32))[:, None] * px
    Z = cam["cz"] - hc
    vl = np.sqrt(X * X + Y * Y + Z * Z)
    hx, hy, hz = X / vl + sv[0], Y / vl + sv[1], Z / vl + sv[2]
    hl = np.sqrt(hx * hx + hy * hy + hz * hz)
    nh = np.clip((nx * hx + ny * hy + nz * hz) / hl, 0, 1)
    fres = (1 - np.clip((X / vl * hx + Y / vl * hy + Z / vl * hz) / hl, 0, 1)) ** 5
    cg = cg + (snow * lit * nh ** 60 * (.12 + 2.5 * fres))[..., None] * L.sun

    ag = float(np.exp(-((sc.sun_alt + .3) / 2.2) ** 2)) * (1 - L.cloud * .85)
    if ag > .01:
        gv = sun_vec(1.5, sc.sun_az)
        gl = np.clip(nx * gv[0] + ny * gv[1] + nz * gv[2] + .1, 0, 1) * sm((hc - 2250 - 300 * max(-sc.sun_alt, 0)) / 700)
        cg = cg + alb * (gl * ag * .3)[..., None] * np.array([1, .36, .24], np.float32)

    refl = R.lin(L.horizon * .75 + L.zenith * .15) * (.7 + .3 * L.direct)
    cg = lerp(cg, refl / R.EV, (water * .85)[..., None])

    cl = np.clip(.3 + .7 * ndl, 0, 1) * lit
    ct = tree * (cl[..., None] * L.sun * .8 + (ao * .75)[..., None] * L.sky)
    return cg, ct, fd


def od(z0, z1, d, Hs):
    x = (z1 - z0) / Hs
    x = np.where(np.abs(x) < 1e-3, 1e-3, x)
    return d * math.exp(-z0 / Hs) * (1 - np.exp(-x)) / x


def render_terrain(sc, L, cam, air):
    h, px, _ = dem()
    parts = [cast(cam, d0, d1) for d1, d0 in zip(CUTS, CUTS[1:])]
    gxs = np.concatenate([p[1][p[0]] for p in parts])
    gys = np.concatenate([p[2][p[0]] for p in parts])
    pad = 64
    x0, x1 = max(0, int(gxs.min()) - pad), min(h.shape[1], int(gxs.max()) + pad)
    y0, y1 = max(0, int(gys.min()) - pad), min(h.shape[0], int(gys.max()) + pad)
    lit = shadows(h, px, sc.sun_alt, sc.sun_az)[y0:y1, x0:x1]
    hc = np.ascontiguousarray(h[y0:y1, x0:x1])
    cg, ct, fd = surface(sc, L, hc, px, lit, cam, x0, y0)

    w = sc.weather
    bm = 3.9 / (4_000 if w.fog else 95_000 * (1 - L.gloom * .75))
    Hs = 3_000 if w.fog else 1_100
    S = R.lin(np.repeat(air, SS, axis=0))[None]
    tex = micro()
    out = []
    for hit, gx, gy, dist, delta in parts:
        co = [(gy - y0).ravel(), (gx - x0).ravel()]
        samp = lambda a: map_coordinates(a, co, order=1, mode="nearest").reshape(hit.shape)
        g = np.stack([samp(cg[..., i]) for i in range(3)], -1)
        t = np.stack([samp(ct[..., i]) for i in range(3)], -1)
        f, hh = samp(fd), samp(hc)
        foot = dist / (cam["f"] * SS)
        u, v = gx * px, gy * px
        tx = lambda s: map_coordinates(tex, [(v.ravel() / s) % 512, (u.ravel() / s) % 512], order=1, mode="wrap").reshape(hit.shape)
        fa = f * 1.5 - .2
        tm = R.smooth((fa - tx(2.3) * .65 - tx(8.0) * .35) / .28 + .5)
        tm = R.lerp(np.clip(fa, 0, 1), tm, np.clip(6 / foot, 0, 1))
        col = R.lerp(g, t, tm[..., None])
        det = (tx(2.2) - .5) * np.clip(5 / foot, 0, 1) + (tx(9.0) - .5) * np.clip(18 / foot, 0, 1)
        col = R.tone(col * (1 + det * .3)[..., None])

        tau = bm * od(cam["cz"] - 500, hh - 500, dist, Hs)[..., None] + RAY * od(cam["cz"], hh, dist, 8_000)[..., None]
        T = np.exp(-tau)
        col = R.enc(col * T + S * (1 - T))

        a = hit.astype(np.float32)[..., None]
        Hh, W = hit.shape[0] // SS, hit.shape[1] // SS
        pm = (col * a).reshape(Hh, SS, W, SS, 3).mean((1, 3))
        am = a.reshape(Hh, SS, W, SS, 1).mean((1, 3))
        out.append(np.concatenate([np.clip(pm / np.maximum(am, 1e-4), 0, 1), am], -1))
    return out
