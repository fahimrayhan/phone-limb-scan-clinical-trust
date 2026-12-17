"""
limbscan.py - phone video -> 3D limb -> circumference + volume
================================================================

NO TRAINING happens here. Both models are used as pretrained, zero-shot
"video in -> 3D out" tools. Our own code is the measuring part:

  video --(extract_frames)--> frames
        --(run_vggt_omega / run_da3)--> depth + cameras per frame
        --(depth_to_points)--> 3D point map (unknown units!)
        --(scale_from_aruco)--> metres, using the printed marker sheet
        --(find_bands)--> the two coloured tape rings = limb axis + cut planes
        --(measure_limb)--> circumference every 5 cm + volume between the rings

Units inside the measuring code: metres. Reported: cm and mL.
"""

from __future__ import annotations

import glob
import json
import os
import time
from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy.spatial import ConvexHull, cKDTree


# --------------------------------------------------------------------------
# 1. Frames from video
# --------------------------------------------------------------------------

def open_video(path):
    """Open a video WITHOUT automatic rotation from its metadata. Newer OpenCV builds
    rotate phone videos to portrait by default, older ones do not; annotations made on
    one would then point at the wrong pixels on the other. Always use the raw frames."""
    cap = cv2.VideoCapture(path)
    if hasattr(cv2, "CAP_PROP_ORIENTATION_AUTO"):
        cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
    return cap

def extract_frames(video_path: str, out_dir: str, n_frames: int = 50,
                   candidates_per_frame: int = 4, max_side: int = 1024,
                   offset: float = 0.0) -> list[str]:
    """Pick n_frames evenly spread over the video, taking the sharpest frame
    in each time window (blur is the main enemy of all 3D methods).
    offset in [0,1): shifts the sampling grid by a fraction of one window, so
    offset=0, 0.33, 0.66 give three DIFFERENT frame sets of the same video
    (used to separate model instability from filming variation)."""
    os.makedirs(out_dir, exist_ok=True)
    cap = open_video(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        raise RuntimeError(f"Cannot read {video_path}")
    n_cand = min(total, n_frames * candidates_per_frame)
    step = (total - 1) / max(n_cand - 1, 1)
    cand_idx = np.clip(np.linspace(0, total - 1, n_cand) + offset * step * candidates_per_frame,
                       0, total - 1).astype(int)
    bins = np.array_split(cand_idx, n_frames)

    paths = []
    for b_i, b in enumerate(bins):
        best, best_score = None, -1.0
        for idx in b:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, frame = cap.read()
            if not ok:
                continue
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            score = cv2.Laplacian(gray, cv2.CV_64F).var()  # sharpness
            if score > best_score:
                best, best_score = frame, score
        if best is None:
            continue
        h, w = best.shape[:2]
        s = max_side / max(h, w)
        if s < 1:
            best = cv2.resize(best, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
        p = os.path.join(out_dir, f"frame_{b_i:04d}.jpg")
        cv2.imwrite(p, best, [cv2.IMWRITE_JPEG_QUALITY, 95])
        paths.append(p)
    cap.release()
    return paths


# --------------------------------------------------------------------------
# 2. Models  (both return the same Recon object so the rest is shared)
# --------------------------------------------------------------------------
@dataclass
class Recon:
    images: np.ndarray       # (N,H,W,3) uint8  - the images the model actually saw
    depth: np.ndarray        # (N,H,W)   float
    conf: np.ndarray         # (N,H,W)   float  - model's own confidence
    extrinsics: np.ndarray   # (N,3,4)   world->camera (OpenCV convention)
    intrinsics: np.ndarray   # (N,3,3)
    model: str = ""
    seconds: float = 0.0     # inference time (model already loaded)
    peak_gb: float = 0.0     # peak GPU memory during inference
    extra: dict = field(default_factory=dict)
    points: np.ndarray | None = None   # (N,H,W,3) world points, if the model gives them directly (Pi3X, MapAnything)


def _gpu_timer_start():
    import torch
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    return time.perf_counter()


def _gpu_timer_stop(t0):
    import torch
    torch.cuda.synchronize()
    return time.perf_counter() - t0, torch.cuda.max_memory_allocated() / 1e9


def load_vggt_omega(checkpoint_path: str):
    import torch
    from vggt_omega.models import VGGTOmega
    model = VGGTOmega().to("cuda").eval()
    model.load_state_dict(torch.load(checkpoint_path, map_location="cpu"))
    return model


def run_vggt_omega(model, image_paths: list[str], resolution: int = 512,
                   mode: str = "balanced") -> Recon:
    """mode='max_size' uses less memory (use it for 200 frames on a 16 GB T4)."""
    import torch
    from vggt_omega.utils.load_fn import load_and_preprocess_images
    from vggt_omega.utils.pose_enc import encoding_to_camera

    images = load_and_preprocess_images(image_paths, mode=mode,
                                        image_resolution=resolution).to("cuda")
    t0 = _gpu_timer_start()
    with torch.inference_mode():
        pred = model(images)
    extr, intr = encoding_to_camera(pred["pose_enc"], pred["images"].shape[-2:])
    secs, peak = _gpu_timer_stop(t0)

    def np_(x):
        x = x.detach().float().cpu().numpy()
        return x[0] if x.shape[0] == 1 else x

    imgs = np_(pred["images"])                       # (N,3,H,W) in [0,1]
    imgs = (np.clip(imgs.transpose(0, 2, 3, 1), 0, 1) * 255).astype(np.uint8)
    depth = np_(pred["depth"])
    if depth.ndim == 4:
        depth = depth[..., 0]
    conf = np_(pred["depth_conf"])
    if conf.ndim == 4:
        conf = conf[..., 0]
    return Recon(imgs, depth, conf, np_(extr)[:, :3, :4], np_(intr),
                 model="VGGT-Omega", seconds=secs, peak_gb=peak)


def load_da3(name: str = "depth-anything/DA3NESTED-GIANT-LARGE-1.1"):
    import torch
    from depth_anything_3.api import DepthAnything3
    # map_location="cuda": the state dict is loaded straight onto the GPU, so the
    # CPU RAM peak is ~1 model copy instead of 2 (Colab has 12.7 GB RAM).
    try:
        m = DepthAnything3.from_pretrained(name, map_location="cuda")
    except TypeError:
        m = DepthAnything3.from_pretrained(name)
    return m.to(torch.device("cuda"))


def run_da3(model, image_paths: list[str], process_res: int = 504,
            name: str = "DA3", ref_view_strategy: str = "middle", use_ray_pose: bool = False) -> Recon:
    """ref_view_strategy: 'middle' for ordered video, 'saddle_balanced' for
    unordered multi-view sets such as PALM's 7 cameras."""
    t0 = _gpu_timer_start()
    pred = model.inference(image_paths, process_res=process_res,
                           ref_view_strategy=ref_view_strategy, use_ray_pose=use_ray_pose)
    secs, peak = _gpu_timer_stop(t0)
    extr = np.asarray(pred.extrinsics)[:, :3, :4]
    conf = pred.conf if pred.conf is not None else np.ones_like(pred.depth)
    return Recon(np.asarray(pred.processed_images), np.asarray(pred.depth),
                 np.asarray(conf), extr, np.asarray(pred.intrinsics),
                 model=name, seconds=secs, peak_gb=peak,
                 extra={"is_metric": int(getattr(pred, "is_metric", 0))})


# --------------------------------------------------------------------------
# 3. Depth -> 3D points (shared, so both models are treated identically)
# --------------------------------------------------------------------------
def depth_to_points(rec: Recon) -> np.ndarray:
    """Per-pixel world coordinates, shape (N,H,W,3). Same maths as the
    VGGT-Omega demo: X_world = R^T (X_cam - t)."""
    if rec.points is not None:
        return rec.points
    n, h, w = rec.depth.shape
    y, x = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    K = rec.intrinsics
    fx, fy = K[:, 0, 0][:, None, None], K[:, 1, 1][:, None, None]
    cx, cy = K[:, 0, 2][:, None, None], K[:, 1, 2][:, None, None]
    d = rec.depth
    cam = np.stack([(x - cx) / fx * d, (y - cy) / fy * d, d], axis=-1)
    R, t = rec.extrinsics[:, :3, :3], rec.extrinsics[:, :3, 3]
    return np.einsum("nji,nhwj->nhwi", R, cam - t[:, None, None, :])


def conf_mask(rec: Recon, keep_top_percent: float = 70.0) -> np.ndarray:
    """Drop the least confident pixels. Percentile (not a fixed value) because
    the two models' confidence scales are different."""
    thr = np.percentile(rec.conf, 100 - keep_top_percent)
    return (rec.conf >= thr) & np.isfinite(rec.depth) & (rec.depth > 0)


# --------------------------------------------------------------------------
# 4. Real size from the printed ArUco sheet
# --------------------------------------------------------------------------
# Layout of make_marker_sheet.py: 4 markers, 50 mm, centres on a 150 x 230 mm
# rectangle. Measure YOUR print with a ruler and edit these if they differ.
MARKER_SIZE_M = 0.050
MARKER_CENTRES_M = {0: (0.000, 0.000), 1: (0.150, 0.000),
                    2: (0.000, 0.230), 3: (0.150, 0.230)}
ARUCO_DICT = cv2.aruco.DICT_4X4_50


def _sample(pts_map, conf_ok, u, v):
    """3D point at sub-pixel (u,v) - nearest valid pixel in a 3x3 window."""
    h, w = conf_ok.shape
    ui, vi = int(round(u)), int(round(v))
    best = None
    for dv in (0, -1, 1):
        for du in (0, -1, 1):
            uu, vv = ui + du, vi + dv
            if 0 <= uu < w and 0 <= vv < h and conf_ok[vv, uu]:
                best = pts_map[vv, uu]
                break
        if best is not None:
            break
    return best


def scale_from_aruco(rec: Recon, pts: np.ndarray, ok: np.ndarray,
                     marker_size=MARKER_SIZE_M, centres=MARKER_CENTRES_M,
                     verbose=True) -> dict:
    """Returns {'scale': metres per model-unit, ...}. Two estimates:
    (a) marker edge length (50 mm) seen in every frame,
    (b) distance between marker centres (15-27 cm) - longer baseline, more accurate.
    We use (b) when at least two markers were found, else (a)."""
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(ARUCO_DICT),
                                  cv2.aruco.DetectorParameters())
    edge_lengths, centre_pts = [], {}
    n_frames_seen = 0
    for i in range(len(rec.images)):
        gray = cv2.cvtColor(rec.images[i], cv2.COLOR_RGB2GRAY)
        corners, ids, _ = det.detectMarkers(gray)
        if ids is None:
            continue
        n_frames_seen += 1
        for c, mid in zip(corners, ids.ravel()):
            c = c.reshape(4, 2)
            P = [_sample(pts[i], ok[i], u, v) for u, v in c]
            if any(p is None for p in P):
                continue
            P = np.array(P)
            edge_lengths += [np.linalg.norm(P[k] - P[(k + 1) % 4]) for k in range(4)]
            centre_pts.setdefault(int(mid), []).append(P.mean(0))

    if not edge_lengths:
        raise RuntimeError("No ArUco markers found - no valid real-world size. "
                           "Keep the marker sheet in view while filming.")
    s_edge = marker_size / np.median(edge_lengths)

    s_centre, pair_scales = None, []
    ids_found = [k for k in centre_pts if k in centres]
    for a_i in range(len(ids_found)):
        for b_i in range(a_i + 1, len(ids_found)):
            a, b = ids_found[a_i], ids_found[b_i]
            d_model = np.linalg.norm(np.median(centre_pts[a], 0) - np.median(centre_pts[b], 0))
            d_true = np.linalg.norm(np.subtract(centres[a], centres[b]))
            pair_scales.append(d_true / d_model)
    if pair_scales:
        s_centre = float(np.median(pair_scales))

    out = {"scale": s_centre if s_centre else float(s_edge),
           "scale_edge": float(s_edge), "scale_centre": s_centre,
           "frames_with_markers": n_frames_seen, "markers_found": sorted(centre_pts)}
    if verbose:
        print(f"[scale] markers {out['markers_found']} in {n_frames_seen} frames | "
              f"edge-based {s_edge:.4f}, centre-based {s_centre} -> using {out['scale']:.4f}")
    return out


# --------------------------------------------------------------------------
# 5. The two coloured tape rings -> limb axis and the two cut planes
# --------------------------------------------------------------------------
# Default: bright BLUE tape. Tune with debug_band_mask() on one frame.
HSV_LO = (95, 120, 60)
HSV_HI = (130, 255, 255)


def band_mask_2d(rgb, lo=HSV_LO, hi=HSV_HI):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    m = cv2.inRange(hsv, np.array(lo), np.array(hi))
    return cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0


def debug_band_mask(rec: Recon, i=0, out="band_debug.jpg", lo=HSV_LO, hi=HSV_HI):
    """Save frame i with detected tape pixels in red - check this before trusting results."""
    img = rec.images[i].copy()
    img[band_mask_2d(img, lo, hi)] = (255, 0, 0)
    cv2.imwrite(out, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    return out


def find_bands(rec: Recon, pts: np.ndarray, ok: np.ndarray, lo=HSV_LO, hi=HSV_HI):
    """3D points of all tape pixels, split into the two rings.
    Returns (centre_distal, centre_proximal, ring_points_list)."""
    P = []
    for i in range(len(rec.images)):
        m = band_mask_2d(rec.images[i], lo, hi) & ok[i]
        P.append(pts[i][m])
    P = np.concatenate(P)
    if len(P) < 50:
        raise RuntimeError("Too few tape pixels found - check colour thresholds "
                           "with debug_band_mask().")
    # robust split into two rings: 2-means along the main direction
    c = np.median(P, 0)
    _, _, vt = np.linalg.svd(P - c, full_matrices=False)
    proj = (P - c) @ vt[0]
    lab = proj > np.median(proj)
    for _ in range(20):
        m0, m1 = proj[~lab].mean(), proj[lab].mean()
        lab = np.abs(proj - m1) < np.abs(proj - m0)
    rings = [P[~lab], P[lab]]
    # remove stray points per ring
    rings = [r[np.linalg.norm(r - np.median(r, 0), axis=1) <
               3 * np.median(np.linalg.norm(r - np.median(r, 0), axis=1)) + 1e-9]
             for r in rings]
    centres = [np.median(r, 0) for r in rings]
    # distal ring = the THINNER one (wrist / ankle)
    radii = [np.median(np.linalg.norm(r - c, axis=1)) for r, c in zip(rings, centres)]
    if radii[0] > radii[1]:
        centres, rings = centres[::-1], rings[::-1]
    return centres[0], centres[1], rings


# --------------------------------------------------------------------------
# 6. Measuring: circumference every 5 cm + volume
# --------------------------------------------------------------------------
def _perp_basis(a):
    tmp = np.array([1.0, 0, 0]) if abs(a[0]) < 0.9 else np.array([0, 1.0, 0])
    u = np.cross(a, tmp); u /= np.linalg.norm(u)
    return u, np.cross(a, u)


def _slice_hull(q2d, n_bins: int = 72):
    """Outline of one slice -> (perimeter, area).
    A tape measure wraps a limb like a convex hull, but a raw hull grabs the
    outermost NOISY points and overestimates. So: split the slice into 72
    angle bins around its centre, take the MEDIAN radius in each bin (robust
    to noise / double surfaces), then take the convex hull of that outline."""
    if len(q2d) < 30:
        return np.nan, np.nan
    c = np.median(q2d, 0)
    for _ in range(2):                                   # re-centre once
        d = q2d - c
        ang = np.arctan2(d[:, 1], d[:, 0])
        rad = np.hypot(d[:, 0], d[:, 1])
        b = ((ang + np.pi) / (2 * np.pi) * n_bins).astype(int) % n_bins
        med = np.full(n_bins, np.nan)
        for i in range(n_bins):
            s = rad[b == i]
            if len(s) >= 3:
                med[i] = np.median(s)
        if np.isfinite(med).sum() < 0.75 * n_bins:      # limb not seen all round
            return np.nan, np.nan
        th = (np.arange(n_bins) + 0.5) / n_bins * 2 * np.pi - np.pi
        ok = np.isfinite(med)
        outline = c + np.stack([np.cos(th[ok]) * med[ok], np.sin(th[ok]) * med[ok]], 1)
        c = outline.mean(0)
    h = ConvexHull(outline)
    return h.area, h.volume                          # 2D: area=perimeter, volume=area


def remove_outliers(X, k=16, std_ratio=2.0):
    tree = cKDTree(X)
    d, _ = tree.query(X, k=k + 1)
    md = d[:, 1:].mean(1)
    return X[md < md.mean() + std_ratio * md.std()]


def measure_limb(points_m: np.ndarray, c_distal: np.ndarray, c_proximal: np.ndarray,
                 circ_every_cm: float = 5.0, slab_mm: float = 6.0,
                 vol_step_mm: float = 2.0, max_radius_m: float = 0.09) -> dict:
    """points_m: (M,3) limb points in METRES (already scaled).
    Distance 0 = distal tape ring (wrist / ankle), measured towards proximal ring."""
    a = c_proximal - c_distal
    L = np.linalg.norm(a); a = a / L
    u, v = _perp_basis(a)
    rel = points_m - c_distal
    t = rel @ a
    radial = rel - np.outer(t, a)
    keep = (t >= -0.005) & (t <= L + 0.005) & (np.linalg.norm(radial, axis=1) < max_radius_m)
    rel, t = rel[keep], t[keep]
    q = np.stack([rel @ u, rel @ v], 1)
    hw = slab_mm / 2000

    def at(d):
        s = np.abs(t - d) < hw
        return _slice_hull(q[s])

    circ = {}
    d = 0.0
    while d <= L * 100 + 1e-6:
        dd = min(max(d / 100, hw), L - hw)   # keep slab fully inside the segment
        circ[f"circ_{int(round(d))}cm"] = at(dd)[0] * 100
        d += circ_every_cm

    step = vol_step_mm / 1000
    centers = np.arange(step / 2, L, step)
    areas = np.array([at(c)[1] for c in centers])
    valid = np.isfinite(areas)
    if valid.sum() < 0.5 * len(areas):
        vol_ml = np.nan
    else:
        areas = np.interp(centers, centers[valid], areas[valid])
        vol_ml = float(areas.sum() * step * 1e6)     # m^3 -> mL
    return {"length_cm": L * 100, "volume_ml": vol_ml, **circ,
            "n_points": int(keep.sum()),
            "_profile": (centers * 100, areas * 1e4)}  # cm, cm^2 (for plots)


# --------------------------------------------------------------------------
# 7. Whole pipeline for one reconstruction
# --------------------------------------------------------------------------
def process(rec: Recon, keep_top_percent=70.0, save_ply: str | None = None,
            hsv_lo=HSV_LO, hsv_hi=HSV_HI, verbose=True) -> dict:
    pts = depth_to_points(rec)
    ok = conf_mask(rec, keep_top_percent)
    sc = scale_from_aruco(rec, pts, ok, verbose=verbose)
    s = sc["scale"]
    c0, c1, _ = find_bands(rec, pts, ok, hsv_lo, hsv_hi)
    P = pts[ok] * s
    C = rec.images[ok]
    # keep only a generous cylinder around the limb before outlier removal (speed)
    a = (c1 - c0) / np.linalg.norm(c1 - c0)
    rel = P - c0 * s
    tt = rel @ a
    near = (np.linalg.norm(rel - np.outer(tt, a), axis=1) < 0.12) & \
           (tt > -0.05) & (tt < np.linalg.norm(c1 - c0) * s + 0.05)
    P, C = P[near], C[near]
    P = remove_outliers(P) if len(P) > 1000 else P
    m = measure_limb(P, c0 * s, c1 * s)
    if save_ply:
        write_ply(save_ply, pts[ok][near] * s, C)
    res = {"model": rec.model, "n_frames": len(rec.images), "seconds": rec.seconds,
           "peak_gpu_gb": rec.peak_gb, "scale": s,
           "scale_edge": sc["scale_edge"], "frames_with_markers": sc["frames_with_markers"],
           **{k: v for k, v in m.items() if not k.startswith("_")},
           **rec.extra}
    res["_profile"] = m["_profile"]
    res["_points"] = P                       # metres, for plotting
    res["_axis"] = (c0 * s, c1 * s)
    if verbose:
        print(json.dumps({k: (round(v, 2) if isinstance(v, float) else v)
                          for k, v in res.items() if not k.startswith("_")}, indent=1))
    return res


def write_ply(path, xyz, rgb=None, max_points=400_000):
    if len(xyz) > max_points:
        idx = np.random.default_rng(0).choice(len(xyz), max_points, replace=False)
        xyz = xyz[idx]; rgb = rgb[idx] if rgb is not None else None
    with open(path, "w") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {len(xyz)}\nproperty float x\nproperty float y\nproperty float z\n")
        if rgb is not None:
            f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        f.write("end_header\n")
        for i, p in enumerate(xyz):
            line = f"{p[0]:.5f} {p[1]:.5f} {p[2]:.5f}"
            if rgb is not None:
                line += f" {rgb[i][0]} {rgb[i][1]} {rgb[i][2]}"
            f.write(line + "\n")


def append_csv(path, row: dict):
    """Append one result row safely. Rows can have different fields (an
    'error', an extra timing column, ...): the file always keeps ONE header
    with the union of all columns, so nothing ever shifts into the wrong column."""
    import pandas as pd
    new = pd.DataFrame([row])
    if not os.path.exists(path):
        new.to_csv(path, index=False); return
    with open(path) as f:
        header = f.readline().rstrip("\n").split(",")
    if set(new.columns) <= set(header):
        new.reindex(columns=header).to_csv(path, mode="a", header=False, index=False)
    else:                                     # new column(s): rewrite once with the union
        old = pd.read_csv(path, low_memory=False)
        cols = header + [c for c in new.columns if c not in header]
        pd.concat([old, new], ignore_index=True).reindex(columns=cols).to_csv(path, index=False)


# --------------------------------------------------------------------------
# 8. Ground truth helpers
# --------------------------------------------------------------------------
def tape_volume_ml(circs_cm: list[float], spacing_cm: float = 5.0) -> float:
    """Clinical 'truncated cone' volume from tape circumferences - a classic
    baseline to compare against water and against the 3D models."""
    c = np.asarray(circs_cm, float)
    v = 0.0
    for c1, c2 in zip(c[:-1], c[1:]):
        v += spacing_cm * (c1 ** 2 + c1 * c2 + c2 ** 2) / (12 * np.pi)
    return float(v)


# --------------------------------------------------------------------------
# 9. Plot: 3D limb + circumference rings (for slides and the live demo)
# --------------------------------------------------------------------------
def plot_limb(res: dict, title: str = "", max_points: int = 60_000):
    """Interactive plotly figure: limb points + a ring at every tape position."""
    import plotly.graph_objects as go
    P = res["_points"]; c0, c1 = res["_axis"]
    if len(P) > max_points:
        P = P[np.random.default_rng(0).choice(len(P), max_points, replace=False)]
    a = (c1 - c0) / np.linalg.norm(c1 - c0); u, v = _perp_basis(a)
    fig = go.Figure(go.Scatter3d(x=P[:, 0], y=P[:, 1], z=P[:, 2], mode="markers",
                                 marker=dict(size=1.2, color="#c9a28c"), name="limb"))
    for k, val in res.items():
        if not (k.startswith("circ_") and np.isfinite(val)):
            continue
        d = float(k[5:-2]) / 100
        r = val / 100 / (2 * np.pi)                   # equivalent circle
        th = np.linspace(0, 2 * np.pi, 80)
        ring = c0 + a * d + r * (np.outer(np.cos(th), u) + np.outer(np.sin(th), v))
        fig.add_trace(go.Scatter3d(x=ring[:, 0], y=ring[:, 1], z=ring[:, 2], mode="lines",
                                   line=dict(width=6, color="#1f5bd6"),
                                   name=f"{k[5:]}: {val:.1f} cm"))
    fig.update_layout(title=f"{title}  |  volume {res['volume_ml']:.0f} mL",
                      scene=dict(aspectmode="data"), margin=dict(l=0, r=0, t=40, b=0))
    return fig
