"""End-to-end test of the card + pen-ring video pipeline WITHOUT a GPU.

Renders synthetic phone videos of an upright forearm (cone, fist on top,
dark pen lines at 5/10/15 cm from the wrist, a grey card on the table), with a
camera path that includes close-ups. A mock model returns depth in an unknown
scale/frame with noise and per-frame pose errors that get WORSE for close-up
frames (what Debb saw). Clicks are computed from the known geometry.
Then the real code runs: cache -> strategies -> runs -> measure -> report."""
import os, sys, shutil, json
import numpy as np, cv2, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
import limbscan as ls, p3_card as pc, p3_video as pv, p3_report as pr

ROOT = os.path.join(HERE, "_vid"); shutil.rmtree(ROOT, ignore_errors=True); os.makedirs(ROOT)
W, H, F = 540, 960, 760.0                      # portrait phone video
K = np.array([[F, 0, W / 2], [0, F, H / 2], [0, 0, 1.0]])
Z_WRIST, Z_ELBOW = 0.25, 0.0                   # forearm upright, elbow on table
CARD_C, CARD_ANG = np.array([0.13, 0.02]), np.deg2rad(25)


def arm(r_wrist, r_elbow):
    k = (r_elbow - r_wrist) / (Z_WRIST - Z_ELBOW)              # radius grows downwards
    return lambda z: r_wrist + k * (Z_WRIST - z)


def look_at(c, tgt):
    f = tgt - c; f /= np.linalg.norm(f)
    r = np.cross(f, [0, 0, 1.0]); r /= np.linalg.norm(r); d = np.cross(f, r)
    R = np.stack([r, d, f]); return R, -R @ c


def cam_path(n, seed):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        th = 2 * np.pi * i / n * 1.05 + rng.normal(0, .02)
        rad = 0.42 if (i // 12) % 3 else 0.17          # every third block of 12 frames = close-ups
        c = np.array([rad * np.cos(th), rad * np.sin(th), 0.16 + 0.06 * np.sin(3 * th)])
        out.append(look_at(c, np.array([0, 0, 0.14])))
    return out


def trace(o, d, rfun):
    """ray vs cone (z in [0, Z_WRIST]), fist sphere, table z=0. returns t, kind"""
    rw, re_ = rfun(Z_WRIST), rfun(0)
    k = (re_ - rw) / Z_WRIST                     # r(z) = rw + k (Z_WRIST - z) = a0 - k z
    a0 = rw + k * Z_WRIST
    dx, dy, dz = d[..., 0], d[..., 1], d[..., 2]
    A = dx ** 2 + dy ** 2 - (k * dz) ** 2
    B = 2 * (o[0] * dx + o[1] * dy + (a0 - k * o[2]) * k * dz)
    C = o[0] ** 2 + o[1] ** 2 - (a0 - k * o[2]) ** 2
    disc = B ** 2 - 4 * A * C
    tc = np.where(disc > 0, (-B - np.sqrt(np.maximum(disc, 0))) / (2 * A), np.inf)
    zc = o[2] + tc * dz
    tc = np.where((tc > 0) & (zc >= 0) & (zc <= Z_WRIST), tc, np.inf)
    sc, sr = np.array([0, 0, Z_WRIST + 0.04]), 0.045
    oc = o - sc; b = (d * oc).sum(-1); cc = (oc ** 2).sum() - sr ** 2
    ds = b ** 2 - cc
    ts = np.where(ds > 0, -b - np.sqrt(np.maximum(ds, 0)), np.inf); ts = np.where(ts > 0, ts, np.inf)
    tp = np.where(dz < 0, -o[2] / dz, np.inf)
    t = np.minimum(np.minimum(tc, ts), tp)
    kind = np.where(t == tc, 1, np.where(t == ts, 2, np.where(np.isfinite(tp) & (t == tp), 3, 0)))
    return t, kind


def render(R, tvec, rfun, w=W, h=H, KK=K):
    o = -R.T @ tvec
    yy, xx = np.mgrid[0:h, 0:w]
    d = np.stack([(xx - KK[0, 2]) / KK[0, 0], (yy - KK[1, 2]) / KK[1, 1], np.ones((h, w))], -1) @ R
    t, kind = trace(o, d, rfun)
    P = o + np.where(np.isfinite(t), t, 0)[..., None] * d
    img = np.full((h, w, 3), 70, np.uint8)
    skin = (kind == 1) | (kind == 2)
    img[skin] = (95, 125, 165)
    tex = (np.sin(P[..., 0] * 900) * np.sin(P[..., 1] * 700) * np.sin(P[..., 2] * 800) * 18).astype(np.int16)
    img[skin] = np.clip(img[skin].astype(np.int16) + tex[skin][:, None], 0, 255).astype(np.uint8)
    for zr in (Z_WRIST - 0.05, Z_WRIST - 0.10, Z_WRIST - 0.15):           # pen lines
        img[(kind == 1) & (np.abs(P[..., 2] - zr) < 0.0012)] = (30, 30, 40)
    table = kind == 3
    img[table] = (215, 215, 210)
    q = P[..., :2] - CARD_C
    ca, sa = np.cos(-CARD_ANG), np.sin(-CARD_ANG)
    qx, qy = q[..., 0] * ca - q[..., 1] * sa, q[..., 0] * sa + q[..., 1] * ca
    card = table & (np.abs(qx) < pc.CARD_W_M / 2) & (np.abs(qy) < pc.CARD_H_M / 2)
    img[card] = (120, 110, 100)
    img[card & (np.abs(qy) < 0.006)] = (40, 40, 40)
    depth = (P - o) @ R[2]
    depth[kind == 0] = 3.0
    return img, depth


def make_video(name, seed, rfun, n=150):
    cams = cam_path(n, seed)
    path = os.path.join(ROOT, "videos", name + ".mp4"); os.makedirs(os.path.dirname(path), exist_ok=True)
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 30, (W, H))
    for R, t in cams:
        vw.write(render(R, t, rfun)[0])
    vw.release()
    json.dump({"cams": [[R.tolist(), t.tolist()] for R, t in cams]}, open(path + ".cams.json", "w"))
    return path, cams


def clicks(R, t, rfun, z_of):
    o = -R.T @ t
    def proj(X):
        x = K @ (R @ X + t); return [float(x[0] / x[2]), float(x[1] / x[2])]
    ca, sa = np.cos(CARD_ANG), np.sin(CARD_ANG)
    corners = []
    for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
        p = np.array([sx * pc.CARD_W_M / 2, sy * pc.CARD_H_M / 2])
        corners.append(proj(np.array([CARD_C[0] + p[0] * ca - p[1] * sa, CARD_C[1] + p[0] * sa + p[1] * ca, 0])))
    rings = []
    for cm in (5, 15):
        z = z_of(cm); dirxy = o[:2] / np.linalg.norm(o[:2])
        rings.append(proj(np.array([*(dirxy * rfun(z)), z])))
    return corners + rings


class MockRunner:
    """Correct geometry + 0.4 % depth noise + per-frame camera error that is 4x
    larger for close-ups, in a random similarity frame, at a DA3-like resolution."""
    def __init__(self, name):
        self.name = name; self.noise = {"mockA": 0.004, "mockB": 0.008}[name]
    def __call__(self, paths, ordered=True, **kw):
        stem = os.path.basename(os.path.dirname(paths[0]))
        meta = json.load(open(os.path.join(ROOT, "videos", stem + ".mp4.cams.json")))
        rfun = RFUN[stem]
        rng = np.random.default_rng(abs(hash((tuple(paths), self.name))) % 2**32)
        w, h = 266, 476                                     # plain resize, multiple of 14 (like DA3/Pi3X)
        KK = K.copy(); KK[0] *= w / W; KK[1] *= h / H
        s = 0.5 + rng.random(); ang = rng.uniform(0, 2 * np.pi)
        Rg = np.array([[np.cos(ang), -np.sin(ang), 0], [np.sin(ang), np.cos(ang), 0], [0, 0, 1]]); tg = rng.normal(size=3)
        imgs, deps, ext = [], [], []
        for p in paths:
            i = int(os.path.splitext(os.path.basename(p))[0])
            R, t = map(np.array, meta["cams"][i])
            img, dep = render(R, t, rfun, w, h, KK)
            o = -R.T @ t
            close = np.linalg.norm(o[:2]) < 0.25
            err = (4 if close else 1) * self.noise
            o_j = o + rng.normal(0, err * 1.5, 3)            # camera position error (m)
            dep = dep * (1 + self.noise * rng.standard_normal(dep.shape)) * (1 + rng.normal(0, err))
            Rn = R @ Rg.T; tn = s * (-R @ o_j) - Rn @ tg
            imgs.append(img[..., ::-1].copy()); deps.append(dep * s); ext.append(np.hstack([Rn, tn[:, None]]))
        n = len(paths)
        return ls.Recon(np.array(imgs), np.array(deps), np.ones((n, h, w)), np.array(ext),
                        np.repeat(KK[None], n, 0), seconds=0.05 * n, peak_gb=1 + 0.1 * n)
    def unload(self): pass


# ---- build videos: limb A filmed 3x, limb B filmed 3x -------------------------
RFUN = {}
specs = {"P1_forearm_r1": (11, (0.027, 0.043)), "P1_forearm_r2": (12, (0.027, 0.043)), "P1_forearm_r3": (13, (0.027, 0.043)),
         "P2_forearm_r1": (21, (0.024, 0.038)), "P2_forearm_r2": (22, (0.024, 0.038)), "P2_forearm_r3": (23, (0.024, 0.038))}
z_of = lambda cm: Z_WRIST - cm / 100
ann_dir = os.path.join(ROOT, "annotations")
vids = []
for name, (seed, (rw, re_)) in specs.items():
    rfun = arm(rw, re_); RFUN[name] = rfun
    path, cams = make_video(name, seed, rfun)
    anchor = None                                           # first normal-distance frame with card + rings in view
    for i, (R, t) in enumerate(cams):
        if np.linalg.norm((-R.T @ t)[:2]) < 0.25:
            continue
        pts = clicks(R, t, rfun, z_of)
        if not all(20 < p[0] < W - 20 and 20 < p[1] < H - 20 for p in pts):
            continue
        _, dep = render(R, t, rfun)
        ca, sa = np.cos(CARD_ANG), np.sin(CARD_ANG)
        vis = True
        for (u, v), (sx, sy) in zip(pts[:4], ((-1, -1), (1, -1), (1, 1), (-1, 1))):
            p = np.array([sx * pc.CARD_W_M / 2, sy * pc.CARD_H_M / 2])
            X = np.array([CARD_C[0] + p[0] * ca - p[1] * sa, CARD_C[1] + p[0] * sa + p[1] * ca, 0])
            vis &= abs(dep[int(v), int(u)] - (R @ X + t)[2]) < 0.01      # corner not hidden behind the arm
        if vis:
            anchor = i; break
    assert anchor is not None, "no frame shows card and rings"
    tape = {str(cm): [round(2 * np.pi * rfun(z_of(cm)) * 100 + e, 2) for e in (-.1, 0, .1)] for cm in (5, 10, 15)}
    pc.make_annotation(path, anchor, (H, W), pts, tape=tape).save(pc.annotation_path(path, ann_dir))
    vids.append(path)
print("videos + annotations built")
ann = pc.Annotation.load(pc.annotation_path(vids[0], ann_dir)); print("tape", ann.tape_mean())

# ---- 1) single perfect reconstruction: does measure() recover the tape? ------
frames = pv.cache_frames(vids[0], os.path.join(ROOT, "cache"))
class Perfect(MockRunner):
    def __init__(self): self.name = "mockA"; self.noise = 0.0
sel, ai = pv.with_anchor(list(range(0, 150, 6)), ann.anchor_frame)
rec = Perfect()(frames.set_index("idx").loc[sel, "path"].tolist())
row, geo = pc.measure(rec, ann, ai, return_points=True)
print("PERFECT:", {k: round(v, 3) for k, v in row.items() if isinstance(v, float)})
print("map_check:", round(pc.check_mapping(cv2.imread(frames.set_index('idx').loc[ann.anchor_frame, 'path']), rec.images[ai], ann.frame_hw), 3))

# ---- 2) all experiments with two mock models --------------------------------
OUT = os.path.join(ROOT, "out")
pv.run_video_experiments(["mockA", "mockB"], vids[:1], ann_dir, OUT, experiments=("subsets", "count", "strategy"),
                         cache_root=os.path.join(ROOT, "cache"), runner_factory=MockRunner)
pv.run_video_experiments(["mockA", "mockB"], vids, ann_dir, OUT, experiments=("refilm",),
                         cache_root=os.path.join(ROOT, "cache"), runner_factory=MockRunner)
df = pd.read_csv(os.path.join(OUT, "video_runs.csv"))
print("runs", len(df), "errors", df["error"].notna().sum() if "error" in df else 0)
if "error" in df and df["error"].notna().any():
    print(df[df["error"].notna()]["error"].value_counts().head())
rd, figs = pr.make_report(OUT, ann_dir)
print(open(os.path.join(rd, "findings.md")).read())
pr.fig_3d(geo, row, "synthetic forearm, perfect reconstruction", os.path.join(rd, "fig7_3d_perfect.png"))
print(sorted(os.listdir(rd)))
