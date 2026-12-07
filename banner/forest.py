import importlib.util, json, math, os, subprocess, sys, tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

import foreground as procedural
import terrain as T
import render as R

HERE = Path(__file__).resolve().parent
ASSETS = Path(os.environ.get("BANNER_ASSETS", HERE.parent / ".assets"))
CUTS = (140.0, 420.0)
FAR = 1700.0
TREE_H = 14.3


def waves(rng, lam, n=7):
    a = rng.uniform(0, 2 * math.pi, n)
    k = 2 * math.pi / (lam * rng.uniform(.75, 1.35, n))
    return np.stack([np.cos(a) * k, np.sin(a) * k, rng.uniform(0, 2 * math.pi, n)], 1)


def wsum(x, y, w):
    return sum(np.sin(x * kx + y * ky + ph) for kx, ky, ph in w) / math.sqrt(len(w) / 2)


def relief():
    rng = np.random.default_rng(7)
    return [(waves(rng, lam), amp) for lam, amp in ((560, 8.0), (230, 4.5), (95, 2.0), (38, .7), (15, .22))]


def gz(x, y, rl):
    d = np.hypot(x, y)
    z = -9 - 9 * R.smooth((d - 15) / 75) - .028 * np.clip(d - 100, 0, None) - np.clip(d - 1380, 0, None) ** 2 / 1400
    k = .2 + .8 * R.smooth(d / 300)
    for w, amp in rl:
        z = z + wsum(x, y, w) * amp * k
    return z


def mesh(rl, tm):
    ds, d = [], 22.0
    while d < FAR:
        ds.append(d)
        d += max(1.0, d * .012)
    y = np.array(ds)[:, None]
    x = y * np.linspace(-tm, tm, 420)[None, :]
    y = np.broadcast_to(y, x.shape)
    return np.stack([x, y, gz(x, y, rl)], -1).astype(np.float32)


def trees(rng, rl, tm):
    c = 7.5
    wa, wb, wc = waves(rng, 150), waves(rng, 50), waves(rng, 240)
    out = []
    for y0 in np.arange(40.0, FAR - 60, c):
        x = np.arange(-y0 * tm, y0 * tm, c) + rng.uniform(0, c)
        x = x + rng.uniform(-c, c, len(x))
        y = y0 + rng.uniform(-c, c, len(x))
        d, t = np.hypot(x, y), x / y
        half = .64 * (1 - R.smooth((d - 100) / 260)) * (1 + .35 * wsum(x, y, wc))
        op = R.smooth((half - np.abs(t - .05 * np.sin(d / 140))) / .04)
        n = .6 * wsum(x, y, wa) + .4 * wsum(x, y, wb)
        p = R.smooth((n * .6 + .55 - 2.4 * op) / .5 + .5)
        keep = rng.random(len(x)) < p
        x, y, d, t, op = x[keep], y[keep], d[keep], t[keep], op[keep]
        z = gz(x, y, rl)
        young = rng.random(len(x)) < .28 + .5 * op
        s = np.where(young, rng.uniform(1.0, 1.45, len(x)), np.clip(1.9 * np.exp(.16 * rng.standard_normal(len(x))), 1.5, 2.5))
        low = np.abs(t) < .36
        s = np.where(low, np.minimum(s, np.maximum(.6, (-z - 1.5) / (TREE_H * .45))), s)
        out.append(np.stack([x, y, z - s * TREE_H * .55, s, rng.uniform(0, 2 * math.pi, len(x)), (rng.random(len(x)) < .35).astype(float)], 1))
    return np.concatenate(out).astype(np.float32)


def depth(pts, rl, cam, W2, H2, ground):
    f, yh = cam["f"], cam["yh"]
    D = np.full((H2, W2), float(np.median(np.hypot(pts[:, 0], pts[:, 1]))) if len(pts) else FAR, np.float32)
    if ground:
        cols = (np.arange(W2) + .5 - W2 / 2) / f
        M = np.full(W2, H2 + 1.0)
        rows = np.arange(H2) + .5
        ds = np.geomspace(60, FAR, 700)
        Ms = np.empty((len(ds), W2))
        for k, d in enumerate(ds):
            M = np.minimum(M, yh - f * gz(cols * d, np.full(W2, d), rl) / d)
            Ms[k] = M
        for c in range(W2):
            K = np.searchsorted(-Ms[:, c], -rows, side="left")
            D[:, c] = ds[np.minimum(K, len(ds) - 1)]
    im = Image.fromarray(D, "F")
    dr = ImageDraw.Draw(im)
    for x, y, z, s, _, _ in pts[np.argsort(-pts[:, 1])]:
        px, pb, pt = W2 / 2 + f * x / y, yh - f * z / y, yh - f * (z + s * TREE_H) / y
        w = f * s * 2.6 / y
        dr.polygon([(px, pt), (px + w, pb), (px - w, pb)], fill=float(math.hypot(x, y)))
    return np.asarray(im)


def blender_python():
    if importlib.util.find_spec("bpy"):
        return sys.executable
    return os.environ.get("BANNER_BPY_PYTHON")


def render_blender(sc, L, W, H, S, margin, samples):
    py = blender_python()
    if not py or not (ASSETS / "fir_tree_01").exists():
        return None
    rng = np.random.default_rng(42)
    hfov = 2 * math.atan(math.tan(math.radians(T.HFOV) / 2) * (W + 2 * margin) / W)
    tm = math.tan(hfov / 2) * 1.1
    rl = relief()
    pts = trees(rng, rl, tm)
    d = np.hypot(pts[:, 0], pts[:, 1])
    sets = [pts[d >= CUTS[1]], pts[(d >= CUTS[0]) & (d < CUTS[1])], pts[d < CUTS[0]]]

    w_ = sc.weather
    line = 600 + sc.snowline * 2600
    gs = float(R.smooth((T.CAM_ALT + 150 - line) / 300))
    if w_.precip[0] == "snow":
        gs = 1.0
    fr = float(np.clip(-w_.temp / 8, 0, 1)) * .5 + (.5 if w_.precip[0] == "snow" else 0)
    tint = {"spring": (.7, .9, .5), "summer": (.62, .8, .45), "autumn": (.75, .75, .5), "winter": (.9, .9, .85)}[sc.season]
    zl, hl = R.lin(L.zenith), R.lin(L.horizon)
    sky = float(L.sky @ R.LUMA)
    moon = sc.moon_frac * .012 * (1 - L.cloud * .8) if sc.moon_alt > 0 and sc.sun_alt < -6 else 0
    res = [int((W + 2 * margin) * S), int(H * S)]
    cfg = dict(
        assets=str(ASSETS), samples=samples, res=res, threads=int(os.environ.get("BANNER_THREADS", 0)),
        hfov=math.degrees(hfov), shift_y=(R.Y_HORIZON - H / 2) / (W + 2 * margin),
        snow=gs, tree_snow=gs * (.25 + .75 * fr), tint=tint,
        zenith=(L.sky * .85 + zl / (float(zl @ R.LUMA) + 1e-4) * sky * .25).tolist(),
        horizon=(L.sky * .9 + hl / (float(hl @ R.LUMA) + 1e-4) * sky * .35).tolist(),
        low=(L.sky * (.25 + .45 * gs)).tolist(),
        sun=L.sun.tolist(), sun_alt=max(sc.sun_alt, .5), sun_rel_az=sc.sun_az - T.HEADING, sun_angle=.6 + 4 * L.cloud,
        moon=[.6 * moon, .72 * moon, moon], moon_alt=sc.moon_alt, moon_rel_az=sc.moon_az - T.HEADING, moon_angle=.5,
    )
    with tempfile.TemporaryDirectory() as tmp:
        tmp = os.environ.get("BANNER_FOREST_DIR", tmp)
        Path(tmp).mkdir(parents=True, exist_ok=True)
        cfg["out"] = tmp
        np.savez(Path(tmp) / "geo.npz", ground=mesh(rl, tm), far=sets[0], mid=sets[1], near=sets[2])
        p = Path(tmp) / "cfg.json"
        p.write_text(json.dumps(cfg))
        r = subprocess.run([py, str(HERE / "forest_scene.py"), str(p)], capture_output=True, text=True)
        if r.returncode != 0 or not (Path(tmp) / "near.npy").exists():
            print(r.stdout[-2000:], r.stderr[-2000:])
            return None
        out = [np.load(Path(tmp) / f"{n}.npy") for n in ("far", "mid", "near")]
    cam = dict(f=(res[0] / 2) / math.tan(hfov / 2), yh=R.Y_HORIZON * S)
    return out, [depth(s, rl, cam, *res, i == 0) for i, s in enumerate(sets)]


def forest(sc, L, W, H, S, margin, air, samples=48):
    got = render_blender(sc, L, W, H, S, margin, samples)
    if got is None:
        print("blender forest unavailable, using procedural trees")
        return procedural.foreground(sc, L, W, H, S, margin)
    layers, deps = got
    w = sc.weather
    bm = 3.9 / (4_000 if w.fog else 95_000 * (1 - L.gloom * .75))
    Hs = 3_000 if w.fog else 1_100
    k = bm * math.exp(-(T.CAM_ALT - 500) / Hs) + T.RAY * math.exp(-T.CAM_ALT / 8_000)
    Sx = R.lin(air)[None]
    rows = []
    for arr, D, shift in zip(layers, deps, (20, 28, 40)):
        a = arr[..., 3:]
        col = R.tone(arr[..., :3] / np.maximum(a, 1e-4))
        Tr = np.exp(-D[..., None] * k)
        col = R.enc(col * Tr + Sx * (1 - Tr))
        rows.append((np.concatenate([np.clip(col, 0, 1), np.clip(a, 0, 1)], -1), shift))
    a = layers[0][..., 3]
    top = np.argmax(a > .5, axis=0).astype(np.float32)
    top[a.max(0) < .5] = H * S
    return rows, top / S
