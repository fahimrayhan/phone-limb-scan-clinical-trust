"""End-to-end test WITHOUT a GPU or real models.
Builds fake PALM subjects (ellipsoid 'hand' + cylinder 'forearm' scan, 7 calibrated
cameras, masks of the hand only) and a mock model that returns noisy depth in an
arbitrary scale/frame, like VGGT/DA3 would. Then runs the real Person-3 code:
run_palm -> analyse_palm -> plot_palm, and the own-video statistics."""
import os, sys, shutil, json
import numpy as np, cv2, pandas as pd, trimesh
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import limbscan as ls, p3_palm, p3_own, p3_stats as st

ROOT = os.path.join(HERE, "_fake" + os.environ.get("BOTH", "")); shutil.rmtree(ROOT, ignore_errors=True)
W, H, F = 612, 512, 700.0
K = np.array([[F, 0, W / 2], [0, F, H / 2], [0, 0, 1.0]])
rng = np.random.default_rng(0)


def look_at(c, target=np.zeros(3)):
    f = target - c; f /= np.linalg.norm(f)
    r = np.cross(f, [0, 0, 1.0]); r /= np.linalg.norm(r); d = np.cross(f, r)
    R = np.stack([r, d, f]); return R, -R @ c


def cams7():
    out = {}
    for i in range(7):
        az = 2 * np.pi * i / 7; el = np.deg2rad((25 + 15 * (i % 2)) * (-1 if (os.environ.get('BOTH') and i % 2) else 1))
        c = 0.6 * np.array([np.cos(az) * np.cos(el), np.sin(az) * np.cos(el), np.sin(el)])
        R, t = look_at(c); out[f"MCU_0{i+1}"] = {"K": K, "Rt": np.hstack([R, t[:, None]])}
    return out


def hit(o, d, axes):
    """ray vs ellipsoid (hand) and x-axis cylinder x<-axes[0]*0.8 (forearm)."""
    a = np.asarray(axes)
    oo, dd = o / a, d / a
    A = (dd ** 2).sum(-1); B = 2 * (oo * dd).sum(-1); C = (oo ** 2).sum() - 1
    disc = B ** 2 - 4 * A * C
    te = np.where(disc > 0, (-B - np.sqrt(np.maximum(disc, 0))) / (2 * A), np.inf)
    r = 0.028
    A2 = d[..., 1] ** 2 + d[..., 2] ** 2; B2 = 2 * (o[1] * d[..., 1] + o[2] * d[..., 2]); C2 = o[1] ** 2 + o[2] ** 2 - r * r
    disc2 = B2 ** 2 - 4 * A2 * C2
    tc = np.where(disc2 > 0, (-B2 - np.sqrt(np.maximum(disc2, 0))) / (2 * A2), np.inf)
    xc = o[0] + tc * d[..., 0]
    tc = np.where((xc < -a[0] * 0.8) & (xc > -0.35), tc, np.inf)
    return te, tc


def make_subject(sid, axes, n_frames=3):
    sd = os.path.join(ROOT, "subjects", sid); md = os.path.join(ROOT, "meshes", sid)
    cams = cams7(); os.makedirs(md, exist_ok=True)
    np.save(os.path.join(sd + "_tmp.npy"), {}) if False else None
    os.makedirs(sd, exist_ok=True)
    np.save(os.path.join(sd, "cameras.npy"), {"cameras": cams}, allow_pickle=True)
    yy, xx = np.mgrid[0:H, 0:W]
    for f in range(n_frames):
        for c, cam in cams.items():
            R, t = cam["Rt"][:, :3], cam["Rt"][:, 3]; o = -R.T @ t
            d = np.stack([(xx - W / 2) / F, (yy - H / 2) / F, np.ones_like(xx, float)], -1) @ R
            te, tc = hit(o, d, axes)
            img = np.full((H, W, 3), 60, np.uint8)
            img[np.isfinite(te) & (te <= tc)] = (200, 150, 120); img[np.isfinite(tc) & (tc < te)] = (90, 90, 160)
            for p in ("images", "masks"): os.makedirs(os.path.join(sd, p, c), exist_ok=True)
            cv2.imwrite(os.path.join(sd, "images", c, f"{f:06d}.jpg"), img)
            cv2.imwrite(os.path.join(sd, "masks", c, f"{f:06d}.png"), ((np.isfinite(te) & (te <= tc)) * 255).astype(np.uint8))
        hand = trimesh.creation.icosphere(subdivisions=4); hand.vertices *= axes
        arm = trimesh.creation.cylinder(radius=0.028, segment=[[-axes[0] * 0.8, 0, 0], [-0.35, 0, 0]])
        cen = arm.triangles_center / axes                    # drop arm faces inside the hand
        arm.update_faces((cen ** 2).sum(1) > 1.0); arm.remove_unreferenced_vertices()
        trimesh.util.concatenate([hand, arm]).export(os.path.join(md, f"scan_{f:06d}.ply"))


SUBJ_AXES = {f"{i:04d}": np.array([0.085, 0.045, 0.02]) * (0.85 + 0.3 * rng.random()) for i in range(int(os.environ.get("NSUBJ", 6)))}
for sid, ax in SUBJ_AXES.items():
    make_subject(sid, ax)
print("fake PALM built")


class MockRunner:
    """Pretends to be a model: correct geometry + depth noise + model-specific
    random similarity transform (unknown scale & frame) + camera jitter."""
    def __init__(self, name, noise):
        self.name, self.noise = name, noise
    def __call__(self, paths, ordered=False, **kw):
        sd = os.path.dirname(os.path.dirname(os.path.dirname(paths[0])))
        sid = os.path.basename(sd); axes = SUBJ_AXES[sid]
        cams = np.load(os.path.join(ROOT, "subjects", sid, "cameras.npy"), allow_pickle=True).item()["cameras"]
        h, w = H // 2, W // 2; Kp = K.copy(); Kp[:2] /= 2
        yy, xx = np.mgrid[0:h, 0:w]
        s = 1.7 + rng.random(); Rg = trimesh.transformations.random_rotation_matrix()[:3, :3]; tg = rng.normal(size=3)
        imgs, deps, ext = [], [], []
        for p in paths:
            c = os.path.basename(os.path.dirname(p)); Rt = cams[c]["Rt"]
            R, t = Rt[:, :3], Rt[:, 3]; o = -R.T @ t
            d = np.stack([(xx - w / 2) / Kp[0, 0], (yy - h / 2) / Kp[1, 1], np.ones_like(xx, float)], -1) @ R
            te, tc = hit(o, d, axes); tt = np.minimum(te, tc); tt[~np.isfinite(tt)] = 2.0
            P = o + tt[..., None] * d; z = (P - o) @ R[2]
            z = z * (1 + self.noise * rng.standard_normal(z.shape))
            # world' = s*Rg*world + tg  ->  new w2c: R' = R Rg^T, t' = s t - R Rg^T tg
            o_j = o + rng.normal(scale=float(os.environ.get("CAMERR", 0.002)), size=3)     # camera error
            t_j = -R @ o_j
            Rn = R @ Rg.T; tn = s * t_j - Rn @ tg
            ext.append(np.hstack([Rn, tn[:, None]])); deps.append(z * s)
            imgs.append(cv2.resize(cv2.imread(p)[..., ::-1], (w, h)))
        n = len(paths)
        return ls.Recon(np.array(imgs), np.array(deps), np.ones((n, h, w)), np.array(ext),
                        np.repeat(Kp[None], n, 0), model=self.name, seconds=0.1 * n * (2 if self.name == "mockA" else 1),
                        peak_gb=1 + 0.2 * n)
    def unload(self): pass


OUT = os.path.join(HERE, "_out" + os.environ.get("BOTH", "")); shutil.rmtree(OUT, ignore_errors=True)
factory = lambda name: MockRunner(name, {"mockA": 0.002, "mockB": 0.01}[name])
p3_palm.run_palm(["mockA", "mockB"], os.path.join(ROOT, "subjects"), os.path.join(ROOT, "meshes"), OUT,
                 max_subjects=6, frames_per_subject=2, subset_sizes=(7, 5, 3), repeats=4, runner_factory=factory)
# resume check: second call must do nothing
p3_palm.run_palm(["mockA"], os.path.join(ROOT, "subjects"), os.path.join(ROOT, "meshes"), OUT,
                 max_subjects=6, frames_per_subject=2, subset_sizes=(7, 5, 3), repeats=4, runner_factory=factory)
df = pd.read_csv(os.path.join(OUT, "palm_runs.csv"))
print("rows", len(df), "errors", df["error"].notna().sum() if "error" in df else 0)
pd.set_option("display.width",250); pd.set_option("display.max_columns",40)
print(df.groupby("model")[["acc_mean_mm", "chamfer_mm", "cam_err_mm", "F@2mm", "sim3_scale", "hand_length_cm", "gt_hand_length_cm"]].mean().round(3))
res = p3_palm.analyse_palm(OUT)
for k, v in res.items():
    print(f"\n== {k}\n{v}")
p3_palm.plot_palm(OUT)
print(sorted(os.listdir(OUT)))
