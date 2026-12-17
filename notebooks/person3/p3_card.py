"""
p3_card.py - measure an arm from a phone video with a CARD + PEN RINGS setup
==========================================================================
Setup (same as Debb's videos, only household items):
  * a bank / ID card flat on the table  (ISO ID-1: 8.56 x 5.40 cm) -> real size
  * pen lines around the forearm at 5, 10, 15 cm from the wrist      -> where to measure
  * tape-measure girths at those lines                              -> ground truth

Once per video you click 6 points in ONE frame (the "anchor" frame):
  4 card corners (going round the card), then the middle of the arm on the
  5 cm line and on the 15 cm line.
That anchor frame is put into EVERY run (in its time position), so the clicks
can be looked up in every reconstruction. The clicks are fixed per video, so
they add no run-to-run variation - only the model and the frame choice vary.

From one reconstruction we get:
  scale       card edges + diagonals in 3D vs 8.56 / 5.40 cm
  checks      card_aspect_err_pct (card shape), ring_check_cm (5->15 cm clicks
              should be 10.0 cm after scaling) - independent sanity checks
  girth_Xcm   perimeter of the arm cross-section at X cm (robust outline,
              like a tape), plus coverage = how much of the circle was seen
  vol_5_15_ml volume between the 5 and 15 cm lines
"""
from __future__ import annotations

import base64
import json
import os
import re
from dataclasses import dataclass, field, asdict

import cv2
import numpy as np
from scipy.spatial import ConvexHull

import limbscan as ls

CARD_W_M, CARD_H_M = 0.0856, 0.0540


# --------------------------------------------------------------------------
# Annotation
# --------------------------------------------------------------------------

def open_video(path):
    """Open a video WITHOUT automatic rotation from its metadata. Newer OpenCV builds
    rotate phone videos to portrait by default, older ones do not; annotations made on
    one would then point at the wrong pixels on the other. Always use the raw frames."""
    cap = cv2.VideoCapture(path)
    if hasattr(cv2, "CAP_PROP_ORIENTATION_AUTO"):
        cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
    return cap

@dataclass
class Annotation:
    video: str
    anchor_frame: int
    frame_hw: tuple                    # (H, W) of the frame that was clicked
    card: list                         # 4 x (u, v) pixel corners, in order round the card
    ring5: tuple                       # (u, v) middle of the arm on the 5 cm line
    ring15: tuple                      # (u, v) middle of the arm on the 15 cm line
    tape: dict = field(default_factory=dict)   # {"5": [16.5], "10": [19.4], ...} cm, repeats allowed
    note: str = ""

    def save(self, path):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        json.dump(asdict(self), open(path, "w"), indent=1)

    @staticmethod
    def load(path):
        d = json.load(open(path))
        d["frame_hw"] = tuple(d["frame_hw"])
        return Annotation(**d)

    def tape_mean(self):
        return {int(k): float(np.mean(v if isinstance(v, (list, tuple)) else [v])) for k, v in self.tape.items()}


def annotation_path(video, ann_dir):
    return os.path.join(ann_dir, os.path.splitext(os.path.basename(video))[0] + ".json")


def parse_tape_txt(path):
    """Reads lines like 'ring 5 cm from wrist:  16.5 cm' (repeats allowed) ->
    {'5': [16.5, ...]}. Lines touching the table etc. are kept; you can drop them."""
    out = {}
    for line in open(path, encoding="utf-8", errors="ignore"):
        m = re.search(r"ring\s*(\d+)\s*cm[^:]*:\s*([\d.]+(?:\s*[,/;]\s*[\d.]+)*)", line, re.I)
        if m:
            vals = [float(x) for x in re.findall(r"[\d.]+", m.group(2))]
            out.setdefault(m.group(1), []).extend(vals)
    return out


def read_frame(video, idx, max_side=None):
    cap = open_video(video)
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
    ok, f = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"cannot read frame {idx} of {video}")
    if max_side and max(f.shape[:2]) > max_side:
        s = max_side / max(f.shape[:2])
        f = cv2.resize(f, (int(f.shape[1] * s), int(f.shape[0] * s)), interpolation=cv2.INTER_AREA)
    return f


def suggest_anchor(video, n_candidates=40, max_side=1024):
    """Sharpest frame among evenly spaced candidates (the card should be
    visible in it - check the preview, and pass anchor_frame=... if not)."""
    cap = open_video(video)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); cap.release()
    best, best_s = 0, -1
    for i in np.linspace(0, n - 1, n_candidates).astype(int):
        f = read_frame(video, i, max_side)
        s = cv2.Laplacian(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
        if s > best_s:
            best, best_s = int(i), s
    return best


def annotate_colab(video, anchor_frame=None, max_side=1024, display_h=760):
    """Click tool for Colab. Click: 4 card corners, then arm middle on the 5 cm
    line, then on the 15 cm line. 'Undo' removes the last click. Returns the
    6 clicks in pixel coordinates of the (max_side-limited) frame."""
    from google.colab import output
    from IPython.display import HTML, display
    if anchor_frame is None:
        anchor_frame = suggest_anchor(video, max_side=max_side)
    f = read_frame(video, anchor_frame, max_side)
    H, W = f.shape[:2]
    ok, buf = cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 90])
    b64 = base64.b64encode(buf).decode()
    dw = int(W * display_h / H)
    labels = ["card corner 1", "card corner 2", "card corner 3", "card corner 4",
              "arm middle on 5 cm line", "arm middle on 15 cm line"]
    html = f"""
<div style="font-family:sans-serif">
 <div id="p3msg" style="font-size:15px;margin:4px 0"><b>Click: {labels[0]}</b></div>
 <button id="p3undo">Undo</button>
 <div><canvas id="p3c" width="{dw}" height="{display_h}" style="cursor:crosshair;border:1px solid #888"></canvas></div>
</div>
<script>
(function() {{
  const labels = {json.dumps(labels)};
  const cv = document.getElementById('p3c'), ctx = cv.getContext('2d');
  const img = new Image(); const pts = [];
  const sx = {W} / {dw}, sy = {H} / {display_h};
  function draw() {{
    ctx.drawImage(img, 0, 0, {dw}, {display_h});
    pts.forEach((p, i) => {{
      ctx.fillStyle = i < 4 ? '#ff2a2a' : '#1f8bff';
      ctx.beginPath(); ctx.arc(p[0] / sx, p[1] / sy, 5, 0, 7); ctx.fill();
      ctx.fillText(String(i + 1), p[0] / sx + 7, p[1] / sy - 7);
    }});
    if (pts.length >= 4) {{
      ctx.strokeStyle = '#ff2a2a'; ctx.beginPath();
      for (let i = 0; i <= 4; i++) {{ const p = pts[i % 4]; i ? ctx.lineTo(p[0]/sx, p[1]/sy) : ctx.moveTo(p[0]/sx, p[1]/sy); }}
      ctx.stroke();
    }}
    document.getElementById('p3msg').innerHTML = pts.length < 6 ?
      '<b>Click: ' + labels[pts.length] + '</b> (' + (pts.length + 1) + '/6)' : '<b>Done - saved.</b>';
  }}
  img.onload = draw;
  img.src = 'data:image/jpeg;base64,{b64}';
  window.p3Done = new Promise(res => {{ window.p3Resolve = res; }});
  cv.addEventListener('click', e => {{
    if (pts.length >= 6) return;
    const r = cv.getBoundingClientRect();
    pts.push([(e.clientX - r.left) * sx, (e.clientY - r.top) * sy]); draw();
    if (pts.length === 6) window.p3Resolve(JSON.stringify(pts));
  }});
  document.getElementById('p3undo').onclick = () => {{ pts.pop(); draw(); }};
}})();
</script>"""
    display(HTML(html))
    pts = json.loads(output.eval_js("window.p3Done", timeout_sec=900))
    return anchor_frame, (H, W), pts


def make_annotation(video, anchor_frame, frame_hw, pts, tape=None, note=""):
    return Annotation(video=os.path.basename(video), anchor_frame=int(anchor_frame),
                      frame_hw=tuple(int(x) for x in frame_hw),
                      card=[list(map(float, p)) for p in pts[:4]],
                      ring5=tuple(map(float, pts[4])), ring15=tuple(map(float, pts[5])),
                      tape=tape or {}, note=note)


def preview(video, ann: Annotation, max_side=1024, out=None):
    """Frame with the 6 clicks drawn on it - check before running experiments."""
    f = read_frame(video, ann.anchor_frame, max_side).copy()
    sy, sx = f.shape[0] / ann.frame_hw[0], f.shape[1] / ann.frame_hw[1]
    c = np.array([[u * sx, v * sy] for u, v in ann.card], np.int32)
    cv2.polylines(f, [c], True, (40, 40, 255), 3)
    for name, p in (("5cm", ann.ring5), ("15cm", ann.ring15)):
        q = (int(p[0] * sx), int(p[1] * sy))
        cv2.circle(f, q, 9, (255, 140, 30), -1)
        cv2.putText(f, name, (q[0] + 12, q[1]), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 140, 30), 2)
    if out:
        cv2.imwrite(out, f)
    return f[..., ::-1]


# --------------------------------------------------------------------------
# Pixel mapping: original frame -> the resolution each model actually used
# --------------------------------------------------------------------------
def map_px(uv, orig_hw, proc_hw):
    """Models resize (DA3, Pi3X: plain resize to a multiple of 14) or resize +
    centre-crop (VGGT 'crop' mode on portrait video). If the aspect ratio is
    (almost) kept -> per-axis scaling, else 'cover' scaling + centre crop."""
    H, W = orig_hw
    h, w = proc_hw
    sx, sy = w / W, h / H
    u, v = uv
    if abs(sx - sy) / max(sx, sy) < 0.04:
        return u * sx, v * sy
    s = max(sx, sy)
    return u * s - (W * s - w) / 2, v * s - (H * s - h) / 2


def check_mapping(orig_bgr, proc_rgb, orig_hw):
    """Correlation between the original frame warped by map_px and what the
    model saw. ~0.9+ means the clicks land on the same spot."""
    h, w = proc_rgb.shape[:2]
    H, W = orig_hw
    o = cv2.resize(orig_bgr, (W, H)) if orig_bgr.shape[:2] != (H, W) else orig_bgr
    x0, y0 = map_px((0, 0), orig_hw, (h, w)); x1, y1 = map_px((W, H), orig_hw, (h, w))
    M = np.float32([[(x1 - x0) / W, 0, x0], [0, (y1 - y0) / H, y0]])
    warped = cv2.warpAffine(cv2.cvtColor(o, cv2.COLOR_BGR2GRAY), M, (w, h))
    p = cv2.cvtColor(proc_rgb, cv2.COLOR_RGB2GRAY)
    a, b = warped.astype(float).ravel(), p.astype(float).ravel()
    return float(np.corrcoef(a, b)[0, 1])


def point3d(pts_map, valid, u, v, win=2):
    """Median 3D point around pixel (u, v); widens the window if needed."""
    h, w = valid.shape
    ui, vi = int(round(u)), int(round(v))
    for r in (win, win * 2, win * 4):
        y0, y1, x0, x1 = max(vi - r, 0), min(vi + r + 1, h), max(ui - r, 0), min(ui + r + 1, w)
        m = valid[y0:y1, x0:x1]
        if m.sum() >= 3:
            return np.median(pts_map[y0:y1, x0:x1][m], 0)
    return None


# --------------------------------------------------------------------------
# Cross-section outline (as in limbscan, but also reports coverage)
# --------------------------------------------------------------------------
def slice_outline(q2d, n_bins=72, min_cov=0.6):
    """-> (perimeter, area, coverage). Median radius per angle bin, convex
    hull of that outline (a tape wraps like a convex hull). coverage = share of
    the 72 directions where the arm surface was seen."""
    if len(q2d) < 30:
        return np.nan, np.nan, 0.0
    c = np.median(q2d, 0)
    cov = 0.0
    for _ in range(3):
        d = q2d - c
        ang = np.arctan2(d[:, 1], d[:, 0]); rad = np.hypot(d[:, 0], d[:, 1])
        b = ((ang + np.pi) / (2 * np.pi) * n_bins).astype(int) % n_bins
        cnt = np.bincount(b, minlength=n_bins)
        med = np.full(n_bins, np.nan)
        for i in np.nonzero(cnt >= 3)[0]:
            med[i] = np.median(rad[b == i])
        ok = np.isfinite(med); cov = ok.mean()
        if cov < min_cov:
            return np.nan, np.nan, float(cov)
        th = (np.arange(n_bins) + 0.5) / n_bins * 2 * np.pi - np.pi
        outline = c + np.stack([np.cos(th[ok]) * med[ok], np.sin(th[ok]) * med[ok]], 1)
        c = outline.mean(0)
    h = ConvexHull(outline)
    return float(h.area), float(h.volume), float(cov)


def outlier_mask(X, k=12, std_ratio=2.5):
    """True for points whose mean distance to k neighbours is not unusually large."""
    from scipy.spatial import cKDTree
    d, _ = cKDTree(X).query(X, k=k + 1)
    md = d[:, 1:].mean(1)
    return md < md.mean() + std_ratio * md.std()


# --------------------------------------------------------------------------
# Measure one reconstruction
# --------------------------------------------------------------------------
def measure(rec, ann: Annotation, anchor_idx: int, rings_cm=(5, 10, 15),
            keep_top_percent=80.0, slab_mm=6.0, ball_cm=9.0, return_points=False):
    pts = ls.depth_to_points(rec)
    ok = ls.conf_mask(rec, keep_top_percent)
    valid_all = np.isfinite(pts).all(-1)
    if rec.depth is not None:
        valid_all &= np.asarray(rec.depth) > 0
    proc_hw = pts.shape[1:3]
    if (ann.frame_hw[0] > ann.frame_hw[1]) != (proc_hw[0] > proc_hw[1]):
        raise RuntimeError(f"orientation mismatch: annotation frame {ann.frame_hw} vs model frames {proc_hw} - "
                           "the video was decoded rotated; delete the frame cache and read it with open_video()")
    A, V = pts[anchor_idx], valid_all[anchor_idx]
    mp = lambda p: map_px(p, ann.frame_hw, proc_hw)

    card = [point3d(A, V, *mp(c)) for c in ann.card]
    r5, r15 = point3d(A, V, *mp(ann.ring5)), point3d(A, V, *mp(ann.ring15))
    if any(x is None for x in card + [r5, r15]):
        raise RuntimeError("a clicked point has no 3D point in this reconstruction")
    card = np.array(card)
    e = [np.linalg.norm(card[i] - card[(i + 1) % 4]) for i in range(4)]
    pair_a, pair_b = (e[0] + e[2]) / 2, (e[1] + e[3]) / 2
    long_, short_ = max(pair_a, pair_b), min(pair_a, pair_b)
    diag = (np.linalg.norm(card[0] - card[2]) + np.linalg.norm(card[1] - card[3])) / 2
    s_est = [CARD_W_M / long_, CARD_H_M / short_, np.hypot(CARD_W_M, CARD_H_M) / diag]
    s = float(np.median(s_est))
    row = {"scale": s, "scale_spread_pct": float((max(s_est) - min(s_est)) / s * 100),
           "card_aspect_err_pct": float((long_ / short_) / (CARD_W_M / CARD_H_M) * 100 - 100)}

    r5m, r15m = r5 * s, r15 * s
    L = np.linalg.norm(r15m - r5m)
    row["ring_check_cm"] = float(L * 100)            # should be ~10.0
    a = (r15m - r5m) / L
    tmp = np.array([1.0, 0, 0]) if abs(a[0]) < 0.9 else np.array([0, 1.0, 0])
    u = np.cross(a, tmp); u /= np.linalg.norm(u); v = np.cross(a, u)

    P = pts[ok] * s
    rel = P - r5m
    t = rel @ a
    near = (t > -0.04) & (t < 0.14) & (np.linalg.norm(rel - np.outer(t, a), axis=1) < ball_cm / 100 + 0.02)
    P, rel, t = P[near], rel[near], t[near]
    if len(P) > 2000:
        idx = outlier_mask(P)
        P, rel, t = P[idx], rel[idx], t[idx]
    hw = slab_mm / 2000

    def section(dist_from_5_m):
        cpt = r5m + a * dist_from_5_m                   # clicked front-surface point at that height
        s_ = (np.abs(t - dist_from_5_m) < hw) & (np.linalg.norm(P - cpt, axis=1) < ball_cm / 100)
        q = np.stack([rel[s_] @ u, rel[s_] @ v], 1)
        return slice_outline(q)

    for rc in rings_cm:
        per, area, cov = section((rc - 5) / 100 * (L / 0.10))   # positions follow the clicked lines
        row[f"girth_{rc}cm"] = per * 100 if np.isfinite(per) else np.nan
        row[f"coverage_{rc}cm"] = cov
    zs = np.arange(hw, L, 0.002)
    areas = np.array([section(z)[1] for z in zs])
    okA = np.isfinite(areas)
    row["vol_5_15_ml"] = float(np.interp(zs, zs[okA], areas[okA]).sum() * 0.002 * 1e6) if okA.mean() > 0.6 else np.nan
    row["n_arm_pts"] = int(len(P))
    if return_points:
        return row, {"P": P, "r5": r5m, "a": a, "u": u, "v": v, "L": L, "card": card * s}
    return row


def tape_volume_5_15(tape_mean):
    """Truncated-cone volume between 5 and 15 cm from the tape girths (clinical formula)."""
    g = [tape_mean.get(k) for k in (5, 10, 15)]
    if any(x is None for x in g):
        return np.nan
    return ls.tape_volume_ml(g, 5.0)


def refine_card(video, ann: Annotation, max_side=None, grow=0.6, debug=False):
    """Snap the 4 clicked card corners to the card's real outline.

    The card is found as the largest connected region near the clicks that
    differs in colour from its surroundings (each pixel of a window around the
    clicks goes to the card colour (median inside the clicks) or to the nearest
    of 3 background colour clusters found outside the clicks, in Lab), then a 4-corner polygon is fitted to its convex
    hull. Corners are returned in the clicked order. Makes the scale objective
    and reproducible instead of depending on click precision. Returns
    (new_card, max_shift_px); keeps the clicks (shift = nan) if no clean
    quadrilateral is found or it differs too much from the clicks in size/shape.
    Clicks must be roughly on the corners (within ~1/3 of the short card side)."""
    f = read_frame(video, ann.anchor_frame)
    H, W = f.shape[:2]
    sy, sx = H / ann.frame_hw[0], W / ann.frame_hw[1]
    C = np.array([[u * sx, v * sy] for u, v in ann.card], np.float32)
    c0 = C.mean(0); half = (C.max(0) - C.min(0)) / 2 * (1 + grow) + 10
    x0, y0 = np.maximum((c0 - half).astype(int), 0)
    x1, y1 = np.minimum((c0 + half).astype(int), [W - 1, H - 1])
    win = f[y0:y1, x0:x1]
    lab = cv2.cvtColor(cv2.GaussianBlur(win, (5, 5), 0), cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
    # seed: the clicked polygon (shrunk) = card, the window border = background
    poly = (C - [x0, y0]).astype(np.int32)
    inside = np.zeros(win.shape[:2], np.uint8)
    cv2.fillConvexPoly(inside, ((poly - poly.mean(0)) * 0.6 + poly.mean(0)).astype(np.int32), 1)
    mu_in = np.median(lab[inside.ravel() == 1], axis=0)
    # background = everything outside the clicked polygon (grown 15 %), modelled as 3 colour clusters
    # (e.g. white / light / dark squares of a checked cloth) so a dark card is not merged with dark squares
    outside = np.ones(win.shape[:2], np.uint8)
    cv2.fillConvexPoly(outside, ((poly - poly.mean(0)) * 1.15 + poly.mean(0)).astype(np.int32), 0)
    bg = lab[outside.ravel() == 1]
    _, _, centers = cv2.kmeans(bg[np.random.default_rng(0).choice(len(bg), min(len(bg), 20000), replace=False)],
                               3, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5), 3,
                               cv2.KMEANS_PP_CENTERS)
    w = np.array([0.5, 1.0, 1.0], np.float32)          # lightness counts half: shading changes L more than colour
    d_in = np.linalg.norm((lab - mu_in) * w, axis=1)
    d_out = np.min(np.linalg.norm((lab[:, None, :] - centers[None]) * w, axis=2), axis=1)
    mask = (d_in < d_out).reshape(win.shape[:2]).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(mask)
    cy, cx = np.clip((C.mean(0) - [x0, y0]).astype(int)[::-1], 0, np.array(mask.shape) - 1)
    k = lbl[cy, cx] if lbl[cy, cx] > 0 else (1 + np.argmax(stats[1:, cv2.CC_STAT_AREA]) if n > 1 else 0)
    if k == 0:
        return ann.card, np.nan
    cnt, _ = cv2.findContours((lbl == k).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    hull = cv2.convexHull(max(cnt, key=cv2.contourArea))
    quad = None
    for eps in np.linspace(0.01, 0.08, 15):
        a = cv2.approxPolyDP(hull, eps * cv2.arcLength(hull, True), True)
        if len(a) == 4:
            quad = a[:, 0, :].astype(np.float32); break
    if quad is None:
        return ann.card, np.nan
    # rounded corners: intersect the 4 straight edges (fit lines to hull points near each side)
    pts = hull[:, 0, :].astype(np.float32); lines = []
    for i in range(4):
        p, q = quad[i], quad[(i + 1) % 4]
        d = q - p; L = np.linalg.norm(d); nrm = np.array([-d[1], d[0]]) / L
        t = (pts - p) @ (d / L); dist = np.abs((pts - p) @ nrm)
        sel = pts[(t > .15 * L) & (t < .85 * L) & (dist < 4)]
        lines.append(cv2.fitLine(sel if len(sel) >= 5 else np.array([p, q]), cv2.DIST_L2, 0, .01, .01).ravel())
    def _x(l1, l2):
        (vx1, vy1, x1_, y1_), (vx2, vy2, x2_, y2_) = l1, l2
        A = np.array([[vx1, -vx2], [vy1, -vy2]]); b = np.array([x2_ - x1_, y2_ - y1_])
        s = np.linalg.solve(A, b)[0]; return np.array([x1_ + s * vx1, y1_ + s * vy1])
    try:
        quad = np.array([_x(lines[i - 1], lines[i]) for i in range(4)], np.float32)
    except np.linalg.LinAlgError:
        pass
    quad += [x0, y0]
    # keep the clicked order: assign each click to its nearest refined corner
    from itertools import permutations
    best = min(permutations(range(4)), key=lambda p: sum(np.linalg.norm(C[i] - quad[p[i]]) for i in range(4)))
    new = quad[list(best)]
    shift = float(np.max(np.linalg.norm(new - C, axis=1)))
    # safety check: refined card must have about the clicked size and shape, otherwise keep the clicks
    area = lambda P: 0.5 * abs(np.dot(P[:, 0], np.roll(P[:, 1], 1)) - np.dot(P[:, 1], np.roll(P[:, 0], 1)))
    side = min(np.linalg.norm(C - np.roll(C, 1, 0), axis=1))
    if not (0.75 < area(new) / area(C) < 1.33) or shift > 0.35 * side or not cv2.isContourConvex(new.astype(np.float32)):
        return (ann.card, np.nan, mask, (x0, y0)) if debug else (ann.card, np.nan)
    new = [[float(u / sx), float(v / sy)] for u, v in new]
    if debug:
        return new, shift, mask, (x0, y0)
    return new, shift
