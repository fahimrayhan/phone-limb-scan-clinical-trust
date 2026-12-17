"""
p3_slides.py - simple, slide-ready figures (one message per figure, big fonts).

  slide_pipeline(...)  input frame -> 3D arm (real colours) -> measured rings
  slide_gif(...)       rotating 3D arm with the 3 measured rings (GIF)
  slide_repeat(...)    same arm filmed 3 times: does the girth come out the same?
  slide_cost(...)      seconds and GPU memory per scan, per model
"""
from __future__ import annotations

import io
import os

import numpy as np
import matplotlib
import matplotlib.pyplot as plt

import limbscan as ls
import p3_card as pc

RINGS = (5, 10, 15)
RC = {5: "#257de0", 10: "#f47230", 15: "#00b894"}           # ring colours (same in every figure)
MC = {"vggt": "#257de0", "vggt-omega": "#f47230", "pi3x": "#00b894", "da3-nested-ray": "#f2a600"}
MN = {"vggt": "VGGT", "vggt-omega": "VGGT-Omega", "pi3x": "Pi3X", "da3-nested-ray": "DA3"}
plt.rcParams.update({"font.size": 13, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 15, "axes.titleweight": "bold"})


def arm_cloud(rec, row, geo, keep_top_percent=80, max_pts=60000, seed=0):
    """Confident points near the measured part of the arm, in arm coordinates (cm):
    t along the arm (0 = wrist side of the 5 cm line... shown as cm from wrist), x/y across.
    Returns (T, X, Y, RGB 0..1)."""
    pts = ls.depth_to_points(rec)
    ok = ls.conf_mask(rec, keep_top_percent) & np.isfinite(pts).all(-1)
    img = np.asarray(rec.images)
    if img.shape[1:3] != pts.shape[1:3]:                     # colours at the model's resolution
        import cv2
        img = np.stack([cv2.resize(i, (pts.shape[2], pts.shape[1])) for i in img])
    P = pts[ok] * row["scale"]; C = img[ok].astype(float) / 255.0
    rel = P - geo["r5"]
    t = rel @ geo["a"]; x = rel @ geo["u"]; y = rel @ geo["v"]
    k = 10 / (geo["L"] * 100)                                # stretch so the pen lines sit at exactly 5/10/15 cm
    T = t * 100 * k + 5
    r = np.hypot(x, y) * 100
    sel = (T > 1) & (T < 19) & (r < 7)
    T, X, Y, C = T[sel], x[sel] * 100, y[sel] * 100, C[sel]
    if len(T) > max_pts:
        i = np.random.default_rng(seed).choice(len(T), max_pts, replace=False)
        T, X, Y, C = T[i], X[i], Y[i], C[i]
    return T, X, Y, C


def outline(q, nb=36):
    """The measured cross-section: median distance from the centre in each of nb
    directions (robust to stray points), closed polygon. Returns (poly, centre)."""
    if len(q) < 20:
        return None, None
    c = np.median(q, 0); d = q - c
    ang = np.arctan2(d[:, 1], d[:, 0]); r = np.hypot(d[:, 0], d[:, 1])
    bins = np.linspace(-np.pi, np.pi, nb + 1); mid = (bins[:-1] + bins[1:]) / 2
    rb = np.array([np.median(r[(ang >= bins[i]) & (ang < bins[i + 1])]) if ((ang >= bins[i]) & (ang < bins[i + 1])).sum() >= 3
                   else np.nan for i in range(nb)])
    ok = np.isfinite(rb)
    if ok.sum() < nb * 0.5:
        return None, c
    rb = np.interp(mid, mid[ok], rb[ok], period=2 * np.pi)
    poly = c + np.c_[rb * np.cos(mid), rb * np.sin(mid)]
    return np.vstack([poly, poly[:1]]), c


def ring_polys(T, X, Y, half=0.3):
    out = {}
    for rc in RINGS:
        s = np.abs(T - rc) < half
        out[rc] = outline(np.c_[X[s], Y[s]])[0], np.c_[X[s], Y[s]]
    return out


def slide_pipeline(video, ann, rec, row, geo, model_name, out_png):
    """3 panels: what goes in, what the model makes, what we measure."""
    T, X, Y, C = arm_cloud(rec, row, geo)
    frame = pc.preview(video, ann)                                     # anchor frame with card + clicks (BGR)
    fig = plt.figure(figsize=(18, 5.6))
    ax0 = fig.add_subplot(1, 3, 1); ax0.imshow(frame); ax0.axis("off")
    ax0.set_title("1. Input: phone video\n(card = ruler, pen lines at 5/15 cm)")
    ax1 = fig.add_subplot(1, 3, 2, projection="3d", computed_zorder=False)
    o = np.argsort(Y)
    ax1.scatter(T[o], X[o], Y[o], c=C[o], s=1.2, lw=0, depthshade=False)
    rp = ring_polys(T, X, Y)
    for rc, (poly, _) in rp.items():
        if poly is not None:
            ax1.plot(np.full(len(poly), rc), poly[:, 0], poly[:, 1], color=RC[rc], lw=4, zorder=10)
    ax1.view_init(elev=15, azim=-70); ax1.set_box_aspect((18, 9, 9))
    ax1.set_xlabel("cm from wrist"); ax1.set_yticks([]); ax1.set_zticks([])
    ax1.set_title(f"2. {model_name}: 3D arm from 20 frames")
    ax2 = fig.add_subplot(1, 3, 3)
    for k, rc in enumerate(RINGS):
        poly, q = rp[rc]
        if poly is None:
            continue
        c = np.median(q, 0); off = (k - 1) * 10
        keep = np.hypot(*(q - c).T) < 8
        ax2.scatter(q[keep, 0] - c[0] + off, q[keep, 1] - c[1], s=3, color=RC[rc], alpha=.25, lw=0)
        ax2.plot(poly[:, 0] - c[0] + off, poly[:, 1] - c[1], color=RC[rc], lw=4, zorder=10)
        tape = ann.tape_mean().get(rc)
        ax2.text(off, -5.8, f"{rc} cm\n{row.get(f'girth_{rc}cm', np.nan):.1f} cm" + (f"\n(tape {tape:.1f})" if tape else ""),
                 ha="center", va="top", fontsize=12, color=RC[rc], weight="bold")
    ax2.set_aspect("equal"); ax2.axis("off"); ax2.set_ylim(-11, 6); ax2.set_xlim(-16, 16)
    ax2.set_title("3. Measure: girth = length\naround each cross-section")
    fig.tight_layout(); fig.savefig(out_png, dpi=150, facecolor="white"); plt.close(fig)
    return out_png


def slide_gif(rec, row, geo, model_name, out_gif, n=36):
    from PIL import Image
    T, X, Y, C = arm_cloud(rec, row, geo, max_pts=25000)
    rp = ring_polys(T, X, Y); frames = []
    for az in np.linspace(0, 360, n, endpoint=False):
        fig = plt.figure(figsize=(7, 4.2)); ax = fig.add_subplot(111, projection="3d", computed_zorder=False)
        ax.scatter(T, X, Y, c=C, s=1.5, lw=0, depthshade=False)
        for rc, (poly, _) in rp.items():
            if poly is not None:
                ax.plot(np.full(len(poly), rc), poly[:, 0], poly[:, 1], color=RC[rc], lw=4, zorder=10)
        ax.view_init(elev=15, azim=az); ax.set_box_aspect((18, 9, 9)); ax.set_axis_off()
        ax.set_title(f"{model_name}: 3D forearm with the measured rings (5 / 10 / 15 cm)", fontsize=12)
        buf = io.BytesIO(); fig.savefig(buf, dpi=90, facecolor="white"); plt.close(fig)
        frames.append(Image.open(buf).convert("RGB").quantize(colors=200))
    frames[0].save(out_gif, save_all=True, append_images=frames[1:], duration=110, loop=0)
    return out_gif


def slide_repeat(ok, tape, out_png, ring=10, qc_tol=0.15):
    """Same arm filmed 3 times. One dot per video (median of its runs), line = tape.
    Runs that fail the pen-line check (5->15 cm not 10 cm +- 15 %) are left out and counted."""
    g = ok[(ok.experiment == "refilm")].copy()
    g["vid"] = g.video.str.extract(r"_r(\d+)\.", expand=False)
    g["qc"] = (g.ring_check_cm - 10).abs() <= 10 * qc_tol
    models = [m for m in MC if m in set(g.model)]
    fig, ax = plt.subplots(figsize=(10, 5.4))
    ax.axhline(tape, color="k", ls="--", lw=1.5)
    top = []
    for i, m in enumerate(models):
        gm = g[(g.model == m) & g.qc]
        med = gm.groupby("vid")[f"girth_{ring}cm"].median()
        xs = i + (np.arange(len(med)) - (len(med) - 1) / 2) * 0.15
        ax.plot(xs, med.values, color=MC[m], lw=1.5, alpha=.5)
        ax.scatter(xs, med.values, s=150, color=MC[m], edgecolor="white", lw=1.5, zorder=3)
        if len(med) > 1:
            ax.text(i, med.max() + 0.35, f"spread {med.max() - med.min():.1f} cm", ha="center", fontsize=12)
            top.append(med.max() + 0.9)
    ax.text(len(models) - 0.5, tape, f" tape {tape:g} cm", va="bottom", ha="right", fontsize=12)
    ax.set_xlim(-0.5, len(models) - 0.5)
    if top: ax.set_ylim(top=max(max(top), tape + 1))
    bads = [int((~g[g.model == m].qc).sum()) for m in models]
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels([MN[m] + (f"\n({b} runs failed\npen-line check)" if b else "") for m, b in zip(models, bads)])
    ax.set_ylabel(f"girth at {ring} cm (cm)")
    ax.set_title("Same arm filmed 3 times (one dot per video)", pad=12)
    fig.tight_layout(); fig.savefig(out_png, dpi=150, facecolor="white"); plt.close(fig)
    return out_png


def slide_cost(df, out_png, n_frames=20):
    d = df[df["error"].isna()] if "error" in df else df
    d = d[d.n_frames == n_frames]
    t = d.groupby("model").agg(sec=("seconds", "median"), gb=("peak_gpu_gb", "max"))
    t = t.loc[[m for m in MC if m in t.index]]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for a, col, lab in ((ax[0], "sec", "seconds per scan"), (ax[1], "gb", "GPU memory (GB)")):
        a.barh([MN[m] for m in t.index], t[col], color=[MC[m] for m in t.index])
        for k, v in enumerate(t[col]):
            a.text(v, k, f" {v:.1f}", va="center", fontsize=12)
        a.set_xlabel(lab); a.invert_yaxis(); a.grid(False)
    ax[0].set_title(f"Speed ({n_frames} frames)"); ax[1].set_title("Memory")
    fig.tight_layout(); fig.savefig(out_png, dpi=150, facecolor="white"); plt.close(fig)
    return out_png
