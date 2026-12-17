"""
p3_own.py - Person 3 experiments on OUR OWN phone videos

  own_repeat : every video x 3 frame samplings (offset 0, 1/3, 2/3) x every model
               -> volume + circumferences.  Videos named ..._r1/_r2/_r3 are
               re-filmings of the same limb (rings left on).
               Gives: CV / ICC / SEM / MDC per model, and the split
               'model instability' (same video, other frames) vs
               'filming' (new video).
  human_baseline : the same statistics for tape measure and water
               (needs repeated measurements in ground_truth.csv)
  speed      : seconds + peak GPU memory vs number of frames for every model,
               OOM recorded as a result (T4 = 16 GB, the 'cheap GPU' case).
"""
from __future__ import annotations

import glob
import os
import re
import time

import numpy as np
import pandas as pd

import limbscan as ls
import p3_stats as st

REP = re.compile(r"_r(\d+)$")


def video_list(video_dir):
    exts = ("*.mp4", "*.MP4", "*.mov", "*.MOV", "*.m4v")
    return sorted(v for e in exts for v in glob.glob(os.path.join(video_dir, e)))


def scan_info(video):
    scan_id = os.path.splitext(os.path.basename(video))[0]
    m = REP.search(scan_id)
    limb_id = REP.sub("", scan_id)
    return scan_id, limb_id, int(m.group(1)) if m else 1


def frames_for(video, work, n, offset):
    sid = scan_info(video)[0]
    out = os.path.join(work, "frames", f"{sid}_n{n}_o{int(offset * 100):02d}")
    have = sorted(glob.glob(os.path.join(out, "*.jpg")))
    return have if len(have) == n else ls.extract_frames(video, out, n_frames=n, offset=offset)


# --------------------------------------------------------------------------
def run_own_repeat(model_names, video_dir, out_dir, n_frames=50,
                   offsets=(0.0, 0.33, 0.66), only_repeats=False, runner_factory=None):
    import p3_models
    runner_factory = runner_factory or p3_models.load
    os.makedirs(os.path.join(out_dir, "ply"), exist_ok=True)
    csv = os.path.join(out_dir, "own_runs.csv")
    done = set()
    if os.path.exists(csv):
        d = pd.read_csv(csv)
        done = set(zip(d.model, d.scan_id, d.offset.round(2)))
    vids = video_list(video_dir)
    if only_repeats:
        vids = [v for v in vids if REP.search(scan_info(v)[0])]
    print(f"{len(vids)} videos")
    # extract all frames first (CPU) so GPU time is only model time
    fsets = {(v, o): frames_for(v, out_dir, n_frames, o) for v in vids for o in offsets}

    for name in model_names:
        todo = [(v, o) for v in vids for o in offsets
                if (name, scan_info(v)[0], round(o, 2)) not in done]
        if not todo:
            print(f"[{name}] all done"); continue
        runner = runner_factory(name)
        for v, o in todo:
            sid, lid, rep = scan_info(v)
            row = dict(model=name, scan_id=sid, limb_id=lid, rep=rep, offset=round(o, 2), n_frames=n_frames)
            try:
                t0 = time.perf_counter()
                rec = runner(fsets[(v, o)], ordered=True)
                res = ls.process(rec, verbose=False,
                                 save_ply=os.path.join(out_dir, "ply", f"{sid}_{name}_o{int(o*100):02d}.ply")
                                 if o == offsets[0] else None)
                row.update({k: val for k, val in res.items() if not k.startswith("_") and k != "model"})
                row["wall_seconds"] = time.perf_counter() - t0
            except Exception as e:
                row["error"] = f"{type(e).__name__}: {str(e)[:200]}"
                try:
                    import torch; torch.cuda.empty_cache()
                except Exception:
                    pass
            ls.append_csv(csv, row)
            print(f"[{name}] {sid} o={o:.2f} vol={row.get('volume_ml', float('nan')):.0f} mL "
                  f"t={row.get('seconds', 0):.1f}s {row.get('error', '')}")
        runner.unload()
    return csv


def analyse_own(out_dir, gt_csv=None):
    df = pd.read_csv(os.path.join(out_dir, "own_runs.csv"))
    ok = df[df["error"].isna()] if "error" in df else df
    measures = ["volume_ml"] + sorted(c for c in ok.columns if re.fullmatch(r"circ_\d+cm", c))
    rows, split_rows = [], []
    for m, g in ok.groupby("model"):
        # SINGLE runs (first frame offset only) -> limbs x repeats matrix. Averaging the
        # offsets first would shrink the noise by ~sqrt(3) and overstate what one scan achieves.
        single = g[g.offset == g.offset.min()]
        for meas in measures:
            Y = single.pivot_table(index="limb_id", columns="rep", values=meas).values
            try:
                s = st.summary(Y)
                lo, hi = st.icc_ci(Y, "2,1")
                rows.append(dict(model=m, measure=meas, runs="single (first offset)", **s, ICC_2_1_CI95=f"[{lo:.2f}, {hi:.2f}]"))
            except ValueError:
                pass
            if g.offset.nunique() > 1:
                sp = st.single_scan_error(g, meas, "limb_id", "rep")
                split_rows.append(dict(model=m, measure=meas, **sp))
    out = {"own_repeatability": pd.DataFrame(rows), "own_model_vs_filming": pd.DataFrame(split_rows)}
    if gt_csv and os.path.exists(gt_csv):
        out["human_baseline"] = human_baseline(gt_csv)
        # accuracy vs water for context (Person 1 owns this, we just reuse it)
    out["own_cost"] = df.groupby("model").agg(seconds=("seconds", "median"),
                                              peak_gpu_gb=("peak_gpu_gb", "max"),
                                              wall_seconds=("wall_seconds", "median")).round(2)
    for k, v in out.items():
        v.round(3).to_csv(os.path.join(out_dir, f"{k}.csv"), index=(k == "own_cost"))
    return out


def human_baseline(gt_csv):
    """Repeatability of the 'truth' itself. Columns used if present:
       water_distal_ml_1..3, water_proximal_ml_1..3  -> segment volume per repeat
       circ_<d>cm, circ_<d>cm_rep2, circ_<d>cm_rep3   -> tape repeats
    Only ONE row per limb is used (the _r1 row) so limbs are not double counted."""
    gt = pd.read_csv(gt_csv)
    gt = gt[gt.scan_id.str.contains(r"_r1$") | ~gt.scan_id.str.contains(r"_r\d+$")]
    gt = gt.drop_duplicates(subset=[c for c in ["person", "limb", "side"] if c in gt] or None)
    rows = []
    reps = [i for i in (1, 2, 3) if f"water_proximal_ml_{i}" in gt and f"water_distal_ml_{i}" in gt]
    if len(reps) >= 2:
        Y = np.stack([gt[f"water_proximal_ml_{i}"] - gt[f"water_distal_ml_{i}"] for i in reps], 1)
        try:
            rows.append(dict(method="water", measure="volume_ml", **st.summary(Y)))
        except ValueError:
            pass
    for c in sorted(c for c in gt.columns if re.fullmatch(r"circ_\d+cm", c)):
        cols = [c] + [f"{c}_rep{i}" for i in (2, 3) if f"{c}_rep{i}" in gt]
        if len(cols) >= 2:
            try:
                rows.append(dict(method="tape", measure=c, **st.summary(gt[cols].values)))
            except ValueError:
                pass
    return pd.DataFrame(rows)


def plot_own(out_dir):
    import matplotlib.pyplot as plt
    df = pd.read_csv(os.path.join(out_dir, "own_runs.csv"))
    ok = df[df["error"].isna()] if "error" in df else df
    limbs = sorted(ok.limb_id.unique()); models = sorted(ok.model.unique())
    fig, ax = plt.subplots(figsize=(max(6, 1.4 * len(limbs)), 4))
    for mi, m in enumerate(models):
        for li, l in enumerate(limbs):
            g = ok[(ok.model == m) & (ok.limb_id == l)]
            x = li + (mi - (len(models) - 1) / 2) * 0.3
            v = g.groupby("rep").volume_ml.mean()                   # one dot per video
            ax.scatter(np.full(len(v), x), v, color=f"C{mi}", s=30, label=m if li == 0 else None)
            ax.scatter(np.full(len(g), x), g.volume_ml, color=f"C{mi}", s=6, alpha=.35)  # frame samplings
    ax.set_xticks(range(len(limbs))); ax.set_xticklabels(limbs, rotation=30, fontsize=8)
    ax.set_ylabel("segment volume (mL)")
    ax.set_title("Same limb filmed 3x (big dots = videos, small = other frame samples)")
    ax.legend(fontsize=8); fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig_own_repeat_dots.png"), dpi=200)
    return fig


# --------------------------------------------------------------------------
def run_speed(model_names, video, out_dir, frame_counts=(8, 16, 32, 64, 100, 150, 200),
              trials=3, runner_factory=None):
    """Same video, growing number of frames. First trial is a warm-up and is
    kept but flagged. OOM -> recorded, larger counts for that model skipped."""
    import p3_models
    runner_factory = runner_factory or p3_models.load
    csv = os.path.join(out_dir, "speed_runs.csv")
    gpu = p3_models.gpu_name()
    fsets = {n: frames_for(video, out_dir, n, 0.0) for n in frame_counts}
    for name in model_names:
        runner = runner_factory(name)
        for n in frame_counts:
            oom = False
            for t in range(trials):
                row = dict(model=name, n_frames=n, trial=t, warmup=t == 0, gpu=gpu)
                try:
                    kw = {"mode": "max_size"} if (name == "vggt-omega" and n > 100) else {}
                    rec = runner(fsets[n], ordered=True, **kw)
                    row.update(seconds=rec.seconds, peak_gpu_gb=rec.peak_gb,
                               mode=kw.get("mode", "default"))
                except Exception as e:
                    row["error"] = f"{type(e).__name__}: {str(e)[:150]}"
                    oom = "out of memory" in str(e).lower() or "OutOfMemory" in type(e).__name__
                    import torch; torch.cuda.empty_cache()
                ls.append_csv(csv, row)
                print(name, n, t, row.get("seconds"), row.get("peak_gpu_gb"), row.get("error", ""))
                if "error" in row:
                    break
            if oom:
                print(f"[{name}] OOM at {n} frames on {gpu} - skipping larger counts")
                break
        runner.unload()
    return csv


def plot_speed(out_dir):
    import matplotlib.pyplot as plt
    df = pd.read_csv(os.path.join(out_dir, "speed_runs.csv"))
    ok = df[(~df.warmup) & df.get("error", pd.Series(index=df.index, dtype=object)).isna()]
    s = ok.groupby(["gpu", "model", "n_frames"]).agg(t=("seconds", "median"), mem=("peak_gpu_gb", "max")).reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for (gpu, m), g in s.groupby(["gpu", "model"]):
        lab = f"{m} ({gpu.replace('NVIDIA ', '')})"
        axes[0].plot(g.n_frames, g.t, "o-", label=lab)
        axes[1].plot(g.n_frames, g.mem, "o-", label=lab)
    errs = df[df.get("error", pd.Series(index=df.index, dtype=object)).notna()]
    for _, r in errs.iterrows():
        axes[1].annotate("OOM", (r.n_frames, 16), color="red", fontsize=8)
    axes[1].axhline(16, ls="--", c="gray"); axes[1].text(5, 16.3, "T4 limit 16 GB", fontsize=8, color="gray")
    axes[0].set(xlabel="frames", ylabel="seconds (median)", title="Speed")
    axes[1].set(xlabel="frames", ylabel="peak GPU memory (GB)", title="Memory")
    axes[0].legend(fontsize=7); fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig_speed_memory.png"), dpi=200)
    return fig
