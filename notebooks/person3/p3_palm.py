"""
p3_palm.py - Person 3 experiments on PALM (facebookresearch/PALM)

PALM gives, per subject and per frame: 7 calibrated camera images, hand masks,
and a 3dMD scan in METRES. That is a real ground truth, so on PALM we can ask:

  A) accuracy      : model's 3D hand vs the 3dMD scan (mm)
  B) repeatability : run the same hand several times with different camera
                     subsets (5 of 7, 3 of 7) - do the results agree?
                     ICC / CV / SEM / MDC over many subjects (n is large here,
                     unlike our own 3-6 limbs)
  C) cost          : seconds and peak GPU memory per run

Real size on PALM: we align the predicted cameras to PALM's calibrated cameras
(similarity transform, Umeyama). That plays the role of the marker sheet in our
own videos. For metric models (da3-nested) the fitted scale also tells us how
far off the model's OWN size estimate was.

Expected layout after unzipping (see prepare_palm.py):
  <palm_root>/<subject>/cameras.npy  images/MCU_0x/*.jpg  masks/MCU_0x/*.png
  <mesh_root>/<subject>/...*.ply|obj|stl   (3dMD scans, one per frame)
"""
from __future__ import annotations

import glob
import itertools
import json
import os
import re
import time

import cv2
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

import limbscan as ls

CAMS = [f"MCU_0{i}" for i in range(1, 8)]
_num = re.compile(r"(\d+)")


def _last_int(path):
    m = _num.findall(os.path.splitext(os.path.basename(path))[0])
    return int(m[-1]) if m else None


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------
def find_subjects(palm_root):
    hits = sorted(glob.glob(os.path.join(palm_root, "**", "cameras.npy"), recursive=True))
    return {os.path.basename(os.path.dirname(h)): os.path.dirname(h) for h in hits}


class PalmSubject:
    def __init__(self, subj_dir, mesh_dir=None):
        self.dir = subj_dir
        self.id = os.path.basename(subj_dir)
        cams = np.load(os.path.join(subj_dir, "cameras.npy"), allow_pickle=True).item()
        cams = cams.get("cameras", cams)
        self.cam_ids = sorted(cams)
        self.K, self.Rt = {}, {}
        for c in self.cam_ids:
            self.K[c] = np.asarray(cams[c]["K"], float)[:3, :3]
            self.Rt[c] = np.asarray(cams[c]["Rt"], float)[:3, :4]     # world->cam, metres
        self.images = {c: sorted(glob.glob(os.path.join(subj_dir, "images", c, "*"))) for c in self.cam_ids}
        self.masks = {c: sorted(glob.glob(os.path.join(subj_dir, "masks", c, "*"))) for c in self.cam_ids}
        # frames present in every camera (matched by number in the file name)
        per_cam = [{_last_int(p): p for p in self.images[c]} for c in self.cam_ids]
        common = set.intersection(*[set(d) for d in per_cam]) if per_cam else set()
        self.frames = sorted(f for f in common if f is not None)
        self._img = {c: d for c, d in zip(self.cam_ids, per_cam)}
        self._msk = {c: {_last_int(p): p for p in self.masks[c]} for c in self.cam_ids}
        # scans
        self.scans = {}
        if mesh_dir and os.path.isdir(mesh_dir):
            files = sorted(f for ext in ("ply", "obj", "stl", "off")
                           for f in glob.glob(os.path.join(mesh_dir, "**", f"*.{ext}"), recursive=True))
            by_num = {_last_int(f): f for f in files}
            if set(self.frames) <= set(by_num):
                self.scans = {f: by_num[f] for f in self.frames}
            elif len(files) == len(self.frames):              # fall back to order
                self.scans = dict(zip(self.frames, files))
            else:
                self.scans = {f: by_num[f] for f in self.frames if f in by_num}

    def describe(self):
        return {"subject": self.id, "cams": self.cam_ids, "n_frames": len(self.frames),
                "n_scans_matched": len(self.scans),
                "example_image": self._img[self.cam_ids[0]].get(self.frames[0]) if self.frames else None,
                "example_scan": next(iter(self.scans.values()), None)}

    def view(self, frame, cams):
        return ([self._img[c][frame] for c in cams],
                [self._msk[c].get(frame) for c in cams])

    def cam_centres(self, cams):
        return np.array([-self.Rt[c][:, :3].T @ self.Rt[c][:, 3] for c in cams])

    def gt_points(self, frame, n=150_000, mask_dilate_px=6, min_ratio=0.8, seed=0):
        """3dMD scan sampled to n surface points, cropped to the HAND with the
        masks: a point is kept if it falls inside the (slightly dilated) hand
        mask in >= min_ratio of the cameras that see it. Removes sleeve,
        forearm and capture-rig bits."""
        import trimesh
        path = self.scans.get(frame)
        if path is None:
            return None
        mesh = trimesh.load(path, force="mesh", process=False)
        if len(mesh.faces):
            P, _ = trimesh.sample.sample_surface(mesh, n, seed=seed)
        else:
            P = np.asarray(mesh.vertices)
        P = np.asarray(P, float)
        inside = np.zeros(len(P)); seen = np.zeros(len(P))
        k = np.ones((2 * mask_dilate_px + 1,) * 2, np.uint8)
        for c in self.cam_ids:
            mp = self._msk[c].get(frame)
            if mp is None:
                continue
            m = cv2.imread(mp, cv2.IMREAD_GRAYSCALE)
            m = cv2.dilate((m > (127 if m.max() > 1 else 0)).astype(np.uint8), k) > 0
            Xc = P @ self.Rt[c][:, :3].T + self.Rt[c][:, 3]
            uv = Xc @ self.K[c].T
            z = uv[:, 2]
            u = np.round(uv[:, 0] / np.maximum(z, 1e-9)).astype(int)
            v = np.round(uv[:, 1] / np.maximum(z, 1e-9)).astype(int)
            ok = (z > 0) & (u >= 0) & (v >= 0) & (u < m.shape[1]) & (v < m.shape[0])
            seen += ok
            inside[ok] += m[v[ok], u[ok]]
        keep = (seen >= 2) & (inside >= min_ratio * np.maximum(seen, 1))
        return P[keep]


def white_background_paths(subj, frame, cams, cache_dir):
    """Optional: PALM images with everything outside the hand mask set to white
    (only used with --background white/both)."""
    out = []
    for c in cams:
        dst = os.path.join(cache_dir, subj.id, "images", c, f"{frame:06d}.jpg")
        if not os.path.exists(dst):
            img = cv2.imread(subj._img[c][frame])
            mp = subj._msk[c].get(frame)
            if mp is not None:
                m = cv2.imread(mp, cv2.IMREAD_GRAYSCALE)
                m = cv2.resize(m, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
                img[m <= (127 if m.max() > 1 else 0)] = 255
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            cv2.imwrite(dst, img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        out.append(dst)
    return out


# --------------------------------------------------------------------------
# Geometry helpers
# --------------------------------------------------------------------------
def umeyama(src, dst, with_scale=True):
    """Find s,R,t minimising |dst - (s R src + t)|."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    S, D = src - mu_s, dst - mu_d
    U, sig, Vt = np.linalg.svd(D.T @ S / len(src))
    E = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        E[2, 2] = -1
    R = U @ E @ Vt
    s = (sig * np.diag(E)).sum() / S.var(0).sum() if with_scale else 1.0
    return s, R, mu_d - s * R @ mu_s


def icp_rigid(P, G, iters=25, max_dist=0.01):
    """Small rigid ICP refinement (no scale). Used only for the second metric
    'shape error after best fit', which removes residual pose error."""
    tree = cKDTree(G)
    Rt, tt = np.eye(3), np.zeros(3)
    Q = P.copy()
    for _ in range(iters):
        d, j = tree.query(Q)
        ok = d < max_dist
        if ok.sum() < 100:
            break
        s, R, t = umeyama(Q[ok], G[j[ok]], with_scale=False)
        Q = Q @ R.T + t
        Rt, tt = R @ Rt, R @ tt + t
    return Q


def _rot_candidates(P, G):
    """Coarse starting rotations: align principal axes of P to those of G,
    trying the 4 proper sign combinations (PCA axes have arbitrary sign)."""
    def axes(X):
        _, _, vt = np.linalg.svd(X - X.mean(0), full_matrices=False)
        return vt
    Vp, Vg = axes(P), axes(G)
    out = []
    for sx, sy in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
        D = np.diag([sx, sy, sx * sy])
        out.append(Vg.T @ D @ Vp)
    return out


def sim3_icp(P, G, tree=None, init=None, iters=25, trim=0.8, fit_pts=5000):
    """Align predicted points P (any units) to scan points G (metres) with
    scale + rotation + translation, by trimmed ICP from several starts
    (camera-based init if given, plus 4 PCA starts). Returns (P_aligned, s, rms).
    Fitted on a subsample (fast), then applied to all of P.
    The scan acts as the 'perfect ruler' - same role as our marker sheet."""
    tree = tree or cKDTree(G)
    P_all, P = P, _sub(P, fit_pts, seed=1)
    gc, gr = G.mean(0), np.sqrt(((G - G.mean(0)) ** 2).sum(1).mean())
    pc = P.mean(0)
    pr = np.sqrt(((P - pc) ** 2).sum(1).mean())
    starts = []
    if init is not None:
        starts.append(init)
    for R0 in _rot_candidates(P, G):
        s0 = gr / pr
        starts.append((s0, R0, gc - s0 * R0 @ pc))
    G_fit = _sub(G, fit_pts, seed=2)

    def step(s, R, t, n):
        for _ in range(n):
            Q = (P @ R.T) * s + t
            # symmetric matching: model->scan AND scan->model, so shrinking the
            # model onto one dense part of the scan is penalised
            d1, j1 = tree.query(Q)
            k1 = d1 <= np.quantile(d1, trim)
            d2, i2 = cKDTree(Q).query(G_fit)
            k2 = d2 <= np.quantile(d2, trim)
            s, R, t = umeyama(np.concatenate([P[k1], P[i2[k2]]]),
                              np.concatenate([G[j1[k1]], G_fit[k2]]), with_scale=True)
        Q = (P @ R.T) * s + t
        d1 = tree.query(Q)[0]; d2 = cKDTree(Q).query(G_fit)[0]
        score = np.sqrt((np.mean(np.sort(d1)[: int(trim * len(d1))] ** 2) +
                         np.mean(np.sort(d2)[: int(trim * len(d2))] ** 2)) / 2)
        return s, R, t, score

    # short run from every start, then refine only the best one (fast)
    best = min((step(*st, 6) for st in starts), key=lambda x: x[3])
    best = step(*best[:3], iters)
    s, R, t, score = best
    return (P_all @ R.T) * s + t, s, score


def surface_metrics(P, G, thresholds=(0.002, 0.005)):
    """P predicted, G ground truth, both metres. Returns mm and F-scores."""
    d_pg = cKDTree(G).query(P)[0]
    d_gp = cKDTree(P).query(G)[0]
    out = {"acc_mean_mm": d_pg.mean() * 1e3, "acc_median_mm": np.median(d_pg) * 1e3,
           "comp_mean_mm": d_gp.mean() * 1e3, "chamfer_mm": (d_pg.mean() + d_gp.mean()) / 2 * 1e3}
    for t in thresholds:
        p, r = (d_pg < t).mean(), (d_gp < t).mean()
        out[f"F@{int(t * 1e3)}mm"] = 2 * p * r / (p + r + 1e-12)
    return out


def hand_size_cm(P):
    """Pose-specific but repeat-comparable size numbers: robust extent along
    the 1st and 2nd principal axes (99.5th - 0.5th percentile)."""
    c = P - np.median(P, 0)
    _, _, vt = np.linalg.svd(c[np.random.default_rng(0).choice(len(c), min(len(c), 20000), replace=False)],
                             full_matrices=False)
    proj = c @ vt[:2].T
    ext = np.percentile(proj, 99.5, axis=0) - np.percentile(proj, 0.5, axis=0)
    return float(ext[0] * 100), float(ext[1] * 100)


def _sub(X, n, seed=0):
    return X if len(X) <= n else X[np.random.default_rng(seed).choice(len(X), n, replace=False)]


def predicted_hand_points(rec, mask_paths, keep_top_percent=80.0, erode_px=2):
    """World points of masked hand pixels (model units). Masks are resized
    (nearest) to the model's processed resolution - both VGGT-Omega and DA3
    resize without cropping for PALM's aspect ratio, so this is exact."""
    pts = ls.depth_to_points(rec)
    ok = ls.conf_mask(rec, keep_top_percent)
    H, W = rec.depth.shape[1:]
    k = np.ones((2 * erode_px + 1,) * 2, np.uint8)
    keep = np.zeros_like(ok)
    for i, mp in enumerate(mask_paths):
        if mp is None:
            continue
        m = cv2.imread(mp, cv2.IMREAD_GRAYSCALE)
        m = (m > (127 if m.max() > 1 else 0)).astype(np.uint8)
        m = cv2.erode(cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST), k) > 0
        keep[i] = m
    sel = ok & keep
    return pts[sel], rec.images[sel]


def pred_cam_centres(rec):
    R, t = rec.extrinsics[:, :, :3], rec.extrinsics[:, :, 3]
    return -np.einsum("nji,nj->ni", R, t)


# --------------------------------------------------------------------------
# One evaluation
# --------------------------------------------------------------------------
def evaluate(rec, subj: PalmSubject, frame, cams, gt=None, gt_tree=None, max_pts=20_000):
    """1) Camera check: align predicted camera centres to PALM's calibrated ones
          -> cam_err_mm (how wrong the model's camera estimate is on this rig).
       2) Shape: align the predicted hand to the 3dMD scan (scale+rot+trans,
          trimmed ICP) and measure the remaining surface error. The scan is the
          'ruler' here, like the marker sheet in our own videos.
       Without a scan, the camera alignment is used for placement."""
    _, mpaths = subj.view(frame, cams)
    P, _ = predicted_hand_points(rec, mpaths)
    row = {"n_pred_pts": len(P)}
    pcam = pred_cam_centres(rec)
    s_c, R_c, t_c = umeyama(pcam, subj.cam_centres(cams))
    row["cam_err_mm"] = float(np.mean(np.linalg.norm((pcam @ R_c.T) * s_c + t_c - subj.cam_centres(cams), axis=1)) * 1e3)
    row["sim3_scale_cams"] = s_c
    if len(P) < 500:
        return row, None
    P = ls.remove_outliers(_sub(P, max_pts))
    if gt is not None and len(gt) > 500:
        Pm, s, rms = sim3_icp(P, gt, tree=gt_tree, init=(s_c, R_c, t_c))
        row.update(sim3_scale=s, align_rms_mm=rms * 1e3)
        row.update(surface_metrics(Pm, gt))
        gL, gW = hand_size_cm(gt)
        row.update(gt_hand_length_cm=gL, gt_hand_width_cm=gW)
    else:
        Pm = (P @ R_c.T) * s_c + t_c
        row["sim3_scale"] = s_c
    L, Wd = hand_size_cm(Pm)
    row.update(hand_length_cm=L, hand_width_cm=Wd)
    return row, Pm


# --------------------------------------------------------------------------
# Experiment driver (resumable: rows already in the CSV are skipped)
# --------------------------------------------------------------------------
def plan_runs(subjects, frames_per_subject=2, subset_sizes=(7, 5, 3), repeats=5, seed=0, frames=None):
    """Same plan for every model (fair comparison)."""
    rng = np.random.default_rng(seed)
    plan = []
    for sid, subj in subjects.items():
        fr = [f for f in subj.frames if (not subj.scans) or f in subj.scans]
        if not fr:
            continue
        if frames:
            chosen = [f for f in frames if f in fr] or fr[:1]
        else:
            chosen = sorted(rng.choice(fr, min(frames_per_subject, len(fr)), replace=False).tolist())
        for f in chosen:
            for k in subset_sizes:
                k = min(k, len(subj.cam_ids))
                combos = list(itertools.combinations(subj.cam_ids, k))
                if k == len(subj.cam_ids):
                    picks = [combos[0]]
                else:
                    idx = rng.choice(len(combos), min(repeats, len(combos)), replace=False)
                    picks = [combos[i] for i in sorted(idx)]
                for r, cams in enumerate(picks):
                    plan.append(dict(subject=sid, frame=int(f), n_views=k, rep=r, cams="|".join(cams)))
    return plan


def run_palm(model_names, palm_root, mesh_root, out_dir, max_subjects=20,
             frames_per_subject=2, subset_sizes=(7, 5, 3), repeats=5, runner_factory=None,
             save_points=True, seed=0, ids=None, background="original", frames=None):
    """ids: optional exact subject ids, else max_subjects spread over all ids.
    frames: optional exact frame numbers, else random per subject.
    background: 'original' | 'white' | 'both'."""
    import p3_models
    runner_factory = runner_factory or p3_models.load
    os.makedirs(os.path.join(out_dir, "palm_points"), exist_ok=True)
    csv = os.path.join(out_dir, "palm_runs.csv")
    done = set()
    if os.path.exists(csv):
        old = pd.read_csv(csv, dtype={"subject": str})
        if "background" not in old:
            old["background"] = "original"
        done = set(zip(old.model, old.subject, old.frame, old.n_views, old.rep, old.background))

    dirs = find_subjects(palm_root)
    if ids:
        sids = [i for i in ids if i in dirs]
    else:                                   # spread over all available ids (more variety)
        allid = sorted(dirs)
        sids = allid[::max(1, len(allid) // max_subjects)][:max_subjects]
    if ids and len(sids) < len(ids):
        print("WARNING missing subjects:", sorted(set(ids) - set(sids)))
    subjects = {s: PalmSubject(dirs[s], os.path.join(mesh_root, s) if mesh_root else None) for s in sids}
    print(json.dumps(next(iter(subjects.values())).describe(), indent=1, default=str))
    plan0 = plan_runs(subjects, frames_per_subject, subset_sizes, repeats, seed, frames)
    bgs = ["original", "white"] if background == "both" else [background]
    plan = [dict(p, background=b) for b in bgs for p in plan0]
    print(f"{len(subjects)} subjects, {len(plan)} runs per model")

    gt_cache = {}
    for name in model_names:
        todo = [p for p in plan if (name, str(p["subject"]), p["frame"], p["n_views"], p["rep"], p["background"]) not in done]
        if not todo:
            print(f"[{name}] all done"); continue
        runner = runner_factory(name)
        for i, p in enumerate(todo):
            subj = subjects[p["subject"]]
            cams = p["cams"].split("|")
            key = (p["subject"], p["frame"])
            if key not in gt_cache:
                g = subj.gt_points(p["frame"], n=60_000) if subj.scans else None
                gt_cache[key] = (g, cKDTree(g) if g is not None and len(g) else None)
                if len(gt_cache) > 8:
                    gt_cache.pop(next(iter(gt_cache)))
            row = dict(model=name, **p)
            try:
                imgs, _ = subj.view(p["frame"], cams)
                if p["background"] == "white":
                    imgs = white_background_paths(subj, p["frame"], cams, os.path.join(out_dir, "palm_white_bg"))
                t0 = time.perf_counter()
                rec = runner(imgs, ordered=False)
                row.update(seconds=rec.seconds, peak_gpu_gb=rec.peak_gb,
                           wall_seconds=time.perf_counter() - t0)
                m, Pm = evaluate(rec, subj, p["frame"], cams, *gt_cache[key])
                row.update(m)
                if save_points and Pm is not None:
                    np.save(os.path.join(out_dir, "palm_points",
                                        f"{name}{'' if p['background'] == 'original' else '-white'}_{p['subject']}_{p['frame']}_{p['n_views']}_{p['rep']}.npy"),
                            _sub(Pm, 20_000).astype(np.float32))
            except Exception as e:                    # OOM etc. is a result too
                row["error"] = f"{type(e).__name__}: {str(e)[:200]}"
                try:
                    import torch; torch.cuda.empty_cache()
                except Exception:
                    pass
            ls.append_csv(csv, row)
            if i % 5 == 0:
                print(f"[{name}] {i + 1}/{len(todo)} {p['subject']} f{p['frame']} {p['n_views']}v r{p['rep']}"
                      f" acc={row.get('acc_mean_mm', float('nan')):.2f}mm chamfer={row.get('chamfer_mm', float('nan')):.2f}mm"
                      f" cam_err={row.get('cam_err_mm', float('nan')):.0f}mm t={row.get('seconds', 0):.2f}s"
                      f"  {row.get('error', '')}", flush=True)
        if hasattr(runner, "unload"):
            runner.unload()
    return csv


# --------------------------------------------------------------------------
# Analysis
# --------------------------------------------------------------------------
def _label(df):
    """'vggt-omega' + white background -> 'vggt-omega-white' (matches saved point files)."""
    if "background" in df:
        df = df.copy()
        df["model"] = np.where(df.background.fillna("original") == "white", df.model + "-white", df.model)
    return df


def pairwise_consistency(out_dir, df):
    """Test-retest disagreement: chamfer (mm) between two reconstructions of
    the SAME hand/frame from different camera subsets. The saved clouds were each
    aligned to the 3dMD scan, so cloud b is first re-aligned to cloud a
    (similarity ICP, no scan involved) - the result is then the disagreement
    between the two reconstructions themselves, not residual error after each
    one was fitted to ground truth separately."""
    rows = []
    g = df[df.n_views < df.n_views.max()].dropna(subset=["n_pred_pts"])
    for (m, s, f, k), grp in g.groupby(["model", "subject", "frame", "n_views"]):
        clouds = []
        for r in grp.rep:
            p = os.path.join(out_dir, "palm_points", f"{m}_{s}_{f}_{k}_{r}.npy")
            if os.path.exists(p):
                clouds.append(np.load(p))
        for a, b in itertools.combinations(range(len(clouds)), 2):
            ca, cb = clouds[a], clouds[b]
            cb = sim3_icp(cb, ca, tree=cKDTree(ca))[0]
            d = (cKDTree(cb).query(ca)[0].mean() + cKDTree(ca).query(cb)[0].mean()) / 2 * 1e3
            rows.append(dict(model=m, subject=s, frame=f, n_views=k, pair_chamfer_mm=d))
    return pd.DataFrame(rows)


def analyse_palm(out_dir):
    import p3_stats as st
    df = _label(pd.read_csv(os.path.join(out_dir, "palm_runs.csv"), dtype={"subject": str}))
    ok = df[df.get("error").isna()] if "error" in df else df
    res = {}

    # A) accuracy (all 7 views)
    full = ok[ok.n_views == ok.n_views.max()]
    cols = [c for c in ["acc_mean_mm", "acc_median_mm", "chamfer_mm", "comp_mean_mm", "F@2mm", "F@5mm",
                        "cam_err_mm", "seconds", "peak_gpu_gb"] if c in full]
    res["accuracy_7views"] = full.groupby("model")[cols].agg(["mean", "std"]).round(3)

    # B) repeatability
    rep_rows = []
    ok = ok.assign(unit=ok.subject.astype(str) + "_" + ok.frame.astype(str))
    for (m, k), g in ok[ok.n_views < ok.n_views.max()].groupby(["model", "n_views"]):
        row = {"model": m, "n_views": k}
        for v in ["hand_length_cm", "hand_width_cm", "acc_mean_mm", "cam_err_mm"]:
            if v not in g:
                continue
            # camera subsets (rep) are exchangeable, unordered draws -> ICC(1,1) is the
            # right model here (reported as ICC_1_1); ICC(2,1) is kept for comparison only.
            Y = g.pivot_table(index="unit", columns="rep", values=v).values
            try:
                s = st.summary(Y)
                row.update({f"{v}_{kk}": vv for kk, vv in s.items() if kk not in ("n_subjects", "k_repeats", "mean")})
                row["n_units"] = s["n_subjects"]
            except ValueError:
                pass
        if m.replace("-white", "") in __import__("p3_models").METRIC_MODELS:
            Y = g.pivot_table(index="unit", columns="rep", values="sim3_scale").values
            row["own_scale_error_pct_mean"] = float(np.nanmean(np.abs(Y - 1)) * 100)
            row["own_scale_CV_pct"] = st.cv_pct(Y)
        rep_rows.append(row)
    res["repeatability"] = pd.DataFrame(rep_rows).round(3)

    pc = pairwise_consistency(out_dir, ok)
    if len(pc):
        res["test_retest_chamfer"] = pc.groupby(["model", "n_views"]).pair_chamfer_mm.agg(
            ["mean", "median", "std", "count"]).round(3)

    # C) cost
    res["cost"] = df.groupby(["model", "n_views"]).agg(
        seconds=("seconds", "median"), peak_gpu_gb=("peak_gpu_gb", "max"),
        runs=("rep", "size"), errors=("error", lambda x: x.notna().sum()) if "error" in df else ("rep", lambda x: 0)
    ).round(3)

    for k, v in res.items():
        v.to_csv(os.path.join(out_dir, f"palm_{k}.csv"))
    return res


def plot_palm(out_dir):
    import matplotlib.pyplot as plt
    df = _label(pd.read_csv(os.path.join(out_dir, "palm_runs.csv"), dtype={"subject": str}))
    ok = df[df["error"].isna()] if "error" in df else df
    figs = []
    # 1) repeat dots: hand length per unit, one dot per repeat (5-view subsets)
    k = sorted(ok.n_views.unique())[-2] if ok.n_views.nunique() > 1 else ok.n_views.max()
    g = ok[ok.n_views == k].assign(unit=lambda d: d.subject.astype(str) + "_" + d.frame.astype(str))
    units = sorted(g.unit.unique())[:12]
    models = sorted(g.model.unique())
    fig, ax = plt.subplots(figsize=(10, 4))
    for mi, m in enumerate(models):
        for ui, u in enumerate(units):
            y = g[(g.model == m) & (g.unit == u)].hand_length_cm
            ax.scatter(np.full(len(y), ui + (mi - (len(models) - 1) / 2) * 0.25), y, s=14,
                       label=m if ui == 0 else None, color=f"C{mi}")
    gt = g[g.unit.isin(units)].groupby("unit").gt_hand_length_cm.first().reindex(units) \
        if "gt_hand_length_cm" in g else None
    if gt is not None:
        ax.scatter(range(len(units)), gt.values, marker="_", s=300, c="k", label="3dMD scan")
    ax.set_xticks(range(len(units))); ax.set_xticklabels(units, rotation=60, fontsize=7)
    ax.set_ylabel("hand length (cm)"); ax.set_title(f"Same hand, {len(set(g.rep))} repeat runs ({k} of 7 cameras)")
    ax.legend(fontsize=8); fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig_palm_repeat_dots.png"), dpi=200); figs.append(fig)

    # 2) accuracy vs time (the 'cheap clinic' trade-off)
    full = ok[ok.n_views == ok.n_views.max()]
    if "acc_mean_mm" in full:
        s = full.groupby("model").agg(t=("seconds", "median"), mem=("peak_gpu_gb", "max"),
                                      ch=("acc_mean_mm", "mean"))
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.scatter(s.t, s.ch, s=40 + 60 * s.mem)
        for m, r in s.iterrows():
            ax.annotate(f"{m}\n{r.mem:.1f} GB", (r.t, r.ch), fontsize=8, xytext=(5, 5), textcoords="offset points")
        ax.set_xlabel("seconds per hand (7 images)"); ax.set_ylabel("surface error vs 3dMD scan (mm)")
        ax.set_title("Accuracy vs cost (bubble = GPU memory)"); fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "fig_palm_accuracy_vs_cost.png"), dpi=200); figs.append(fig)
    return figs
