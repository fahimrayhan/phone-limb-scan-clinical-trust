"""
p3_video.py - Person 3 experiments on our own phone videos (card + pen rings)
============================================================================
"Can a clinic trust ONE scan?"  Every experiment only changes WHICH FRAMES go
into the model; the video, the clicks and the measuring code stay fixed.

  E1 subsets   N=20 frames, K random subsets of the same video
               -> how much does a single run vary?  (Debb: 20 vs 40 frames = 15%)
  E2 count     N in {10, 20, 40, 60}, K runs each      -> does more frames help?
  E3 strategy  N=20 with 5 ways of choosing frames, K runs each:
               uniform | random | sharpest | far (2-pass: drop close-ups) | spread
               -> is it the CHOICE of frames, not the number? (Debb's hint)
  E4 ensemble  (no new runs) median of k runs, k=1..K, from E1
               -> how many runs until the answer is stable? + uncertainty bar
  E5 refilm    videos ..._r1, _r2, _r3 of the same arm (rings left on)
               -> filming vs model variation, ICC / SEM / MDC vs the tape
  Cost         every run logs seconds + peak GPU memory

Frames are decoded ONCE per video into a local cache (fast disk), with a
sharpness score per frame. Each run = chosen frames + the clicked anchor frame
(put in its time position). Results append to <out>/video_runs.csv, finished
runs are skipped -> safe to re-run after a Colab disconnect.
"""
from __future__ import annotations

import glob
import json
import os
import re
import time

import cv2
import numpy as np
import pandas as pd

import limbscan as ls
import p3_card as pc

REP = re.compile(r"_r(\d+)$")


# --------------------------------------------------------------------------
# Frame cache
# --------------------------------------------------------------------------
def cache_frames(video, cache_root, max_side=1024, step=1):
    """All frames (every `step`-th) as JPEG + sharpness.csv. Returns DataFrame
    with columns idx, path, sharp."""
    stem = os.path.splitext(os.path.basename(video))[0]
    d = os.path.join(cache_root, stem)
    meta = os.path.join(d, "frames.csv")
    if os.path.exists(meta):
        return pd.read_csv(meta)
    os.makedirs(d, exist_ok=True)
    cap = pc.open_video(video)
    rows, i = [], 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if i % step == 0:
            if max(f.shape[:2]) > max_side:
                s = max_side / max(f.shape[:2])
                f = cv2.resize(f, (int(f.shape[1] * s), int(f.shape[0] * s)), interpolation=cv2.INTER_AREA)
            p = os.path.join(d, f"{i:05d}.jpg")
            cv2.imwrite(p, f, [cv2.IMWRITE_JPEG_QUALITY, 93])
            g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
            rows.append((i, p, float(cv2.Laplacian(g, cv2.CV_64F).var())))
        i += 1
    cap.release()
    df = pd.DataFrame(rows, columns=["idx", "path", "sharp"])
    df.to_csv(meta, index=False)
    return df


# --------------------------------------------------------------------------
# Frame selection strategies (all exclude the anchor; it is added later)
# --------------------------------------------------------------------------
def _bins(idx, n):
    return [b for b in np.array_split(np.asarray(idx), n) if len(b)]


def select(strategy, frames: pd.DataFrame, n, rep, anchor, pass1=None, seed=0):
    rng = np.random.default_rng(seed * 1000 + rep)
    pool = frames[frames.idx != anchor].reset_index(drop=True)
    idx = pool.idx.values
    if strategy == "random":
        return sorted(rng.choice(idx, min(n, len(idx)), replace=False).tolist())
    if strategy == "uniform":                       # even spacing, grid shifted per repeat
        bins = _bins(idx, n)
        return [int(b[min(len(b) - 1, int(len(b) * ((rep * 0.37) % 1)))]) for b in bins]
    if strategy == "sharpest":                      # sharpest frame per time window (random among top 3)
        out = []
        for b in _bins(np.arange(len(pool)), n):
            sub = pool.iloc[b].sort_values("sharp", ascending=False).head(3)
            out.append(int(sub.idx.values[rng.integers(len(sub))]))
        return sorted(out)
    if strategy in ("far", "spread"):
        if pass1 is None:
            raise ValueError(f"strategy {strategy} needs a pass-1 reconstruction")
        dist = np.interp(idx, pass1["idx"], pass1["dist_m"])          # camera-to-arm distance per frame
        if strategy == "far":                       # drop the closest 30 % (close-ups), then uniform
            keep = idx[dist >= np.quantile(dist, 0.30)]
            bins = _bins(keep, n)
            return [int(b[rng.integers(len(b))]) for b in bins]
        az = np.interp(idx, pass1["idx"], np.unwrap(pass1["az"]))     # angle around the arm
        az = np.mod(az, 2 * np.pi)
        ok = dist >= np.quantile(dist, 0.15)
        out = []
        edges = np.linspace(0, 2 * np.pi, n + 1) + rng.uniform(0, 2 * np.pi / n)
        for k in range(n):
            lo, hi = np.mod(edges[k], 2 * np.pi), np.mod(edges[k + 1], 2 * np.pi)
            m = ok & ((az >= lo) & (az < hi) if lo < hi else (az >= lo) | (az < hi))
            if m.any():
                cand = idx[m]
                out.append(int(cand[rng.integers(len(cand))]))
        extra = [i for i in rng.permutation(idx[ok]) if i not in out][: max(0, n - len(out))]
        return sorted(out + [int(i) for i in extra])
    raise ValueError(strategy)


def with_anchor(sel, anchor):
    s = sorted(set(sel) | {anchor})
    return s, s.index(anchor)


# --------------------------------------------------------------------------
# Pass 1 for 'far' / 'spread': where was the camera for each frame?
# --------------------------------------------------------------------------
def pass1_geometry(runner, frames, ann, n=40):
    idx = frames.idx.values
    sel = [int(b[len(b) // 2]) for b in _bins(idx[idx != ann.anchor_frame], n)]
    sel, ai = with_anchor(sel, ann.anchor_frame)
    paths = frames.set_index("idx").loc[sel, "path"].tolist()
    rec = runner(paths, ordered=True)
    row, geo = pc.measure(rec, ann, ai, return_points=True)
    R, t = rec.extrinsics[:, :, :3], rec.extrinsics[:, :, 3]
    C = -np.einsum("nji,nj->ni", R, t) * row["scale"]              # camera centres, metres
    centre = geo["r5"] + geo["a"] * geo["L"] / 2                    # middle of the measured segment (front surface)
    rel = C - centre
    along = rel @ geo["a"]
    perp = rel - np.outer(along, geo["a"])
    dist = np.linalg.norm(rel, axis=1)
    az = np.arctan2(perp @ geo["v"], perp @ geo["u"])
    return {"idx": np.array(sel), "dist_m": dist, "az": az}


# --------------------------------------------------------------------------
# Experiment plan
# --------------------------------------------------------------------------
EXPERIMENTS = {
    "subsets":  [("random", 20, k) for k in range(8)],
    "count":    [("uniform", n, k) for n in (10, 20, 40, 60) for k in range(3)],
    "strategy": [(s, 20, k) for s in ("uniform", "random", "sharpest", "far", "spread") for k in range(4)],
    "refilm":   [("uniform", 20, k) for k in range(6)],   # 6 frame samples per video -> SD_frames with 5 df per video
}


def run_video_experiments(models, videos, ann_dir, out_dir, experiments=("subsets", "count", "strategy"),
                          cache_root="/content/frame_cache", runner_factory=None, seed=0):
    import p3_models
    runner_factory = runner_factory or p3_models.load
    os.makedirs(out_dir, exist_ok=True)
    csv = os.path.join(out_dir, "video_runs.csv")
    done = set()
    if os.path.exists(csv):
        d = pd.read_csv(csv)
        done = set(zip(d.model, d.video, d.experiment, d.strategy, d.n_frames, d.rep))

    jobs = []
    for v in videos:
        ap = pc.annotation_path(v, ann_dir)
        if not os.path.exists(ap):
            print(f"skip {os.path.basename(v)}: no annotation yet ({ap})"); continue
        stem = os.path.splitext(os.path.basename(v))[0]
        for e in experiments:
            if e == "refilm" and not REP.search(stem):
                continue
            for strat, n, k in EXPERIMENTS[e]:
                jobs.append((v, ap, e, strat, n, k))
    print(f"{len(jobs)} runs per model planned")

    frames_of, mapchk = {}, set()
    for name in models:
        todo = [j for j in jobs if (name, os.path.basename(j[0]), j[2], j[3], j[4], j[5]) not in done]
        if not todo:
            print(f"[{name}] all done"); continue
        runner = runner_factory(name)
        pass1 = {}
        for i, (v, ap, e, strat, n, k) in enumerate(todo):
            ann = pc.Annotation.load(ap)
            if v not in frames_of:
                frames_of[v] = cache_frames(v, cache_root)
            frames = frames_of[v]
            row = dict(model=name, video=os.path.basename(v), experiment=e, strategy=strat, n_frames=n, rep=k)
            try:
                p1 = None
                if strat in ("far", "spread"):
                    if v not in pass1:
                        t0 = time.perf_counter()
                        pass1[v] = pass1_geometry(runner, frames, ann)
                        pass1[v]["seconds"] = time.perf_counter() - t0
                    p1 = pass1[v]
                    row["pass1_seconds"] = p1["seconds"]
                sel = select(strat, frames, n, k, ann.anchor_frame, p1, seed)
                sel, ai = with_anchor(sel, ann.anchor_frame)
                paths = frames.set_index("idx").loc[sel, "path"].tolist()
                t0 = time.perf_counter()
                rec = runner(paths, ordered=True)
                row.update(seconds=rec.seconds, peak_gpu_gb=rec.peak_gb)
                if (v, name) not in mapchk:       # once per video+model: do clicks land on the same spot?
                    a0 = cv2.imread(frames.set_index("idx").loc[ann.anchor_frame, "path"])
                    row["map_check"] = pc.check_mapping(a0, rec.images[ai], ann.frame_hw)
                    mapchk.add((v, name))
                row.update(pc.measure(rec, ann, ai))
                row["wall_seconds"] = time.perf_counter() - t0
                row["frames"] = " ".join(map(str, sel))
                row.update({f"model_{kk}": vv for kk, vv in rec.extra.items()})
            except Exception as ex:
                row["error"] = f"{type(ex).__name__}: {str(ex)[:200]}"
                try:
                    import torch; torch.cuda.empty_cache()
                except Exception:
                    pass
            ls.append_csv(csv, row)
            g = " ".join(f"{row.get(f'girth_{r}cm', np.nan):.1f}" for r in (5, 10, 15))
            print(f"[{name}] {i + 1}/{len(todo)} {row['video'][:24]} {e}/{strat} N={n} r{k}: girth {g} cm"
                  f"  ring_check={row.get('ring_check_cm', np.nan):.1f}  t={row.get('seconds', 0):.1f}s {row.get('error', '')}",
                  flush=True)
        runner.unload()
    return csv


# --------------------------------------------------------------------------
# Analysis
# --------------------------------------------------------------------------
RINGS = (5, 10, 15)


def load_runs(out_dir, ann_dir):
    df = pd.read_csv(os.path.join(out_dir, "video_runs.csv"))
    ok = df[df["error"].isna()].copy() if "error" in df else df.copy()
    tape = {}
    for v in ok.video.unique():
        ap = os.path.join(ann_dir, os.path.splitext(v)[0] + ".json")
        if os.path.exists(ap):
            tape[v] = pc.Annotation.load(ap).tape_mean()
    for r in RINGS:
        ok[f"tape_{r}cm"] = ok.video.map(lambda v: tape.get(v, {}).get(r, np.nan))
        ok[f"err_{r}cm"] = ok[f"girth_{r}cm"] - ok[f"tape_{r}cm"]
        ok[f"errpct_{r}cm"] = 100 * ok[f"err_{r}cm"] / ok[f"tape_{r}cm"]
    ok["abs_errpct_mean"] = ok[[f"errpct_{r}cm" for r in RINGS]].abs().mean(1)
    ok["limb_id"] = ok.video.str.replace(r"\.\w+$", "", regex=True).str.replace(REP, "", regex=True)
    return df, ok


def spread_table(ok, by):
    """Per group: mean girth, SD across runs, CV%, range, mean |error| % vs tape."""
    rows = []
    for key, g in ok.groupby(by):
        key = key if isinstance(key, tuple) else (key,)
        r = dict(zip(by, key)); r["runs"] = len(g)
        for c in RINGS:
            x = g[f"girth_{c}cm"].dropna()
            if len(x) == 0:
                continue
            r[f"mean_{c}"] = x.mean(); r[f"sd_{c}"] = x.std(ddof=1) if len(x) > 1 else np.nan
            r[f"cv%_{c}"] = 100 * r[f"sd_{c}"] / x.mean() if len(x) > 1 else np.nan
            r[f"range_{c}"] = x.max() - x.min()
            r[f"abserr%_{c}"] = g[f"errpct_{c}cm"].abs().mean()
        r["cv%_avg"] = np.nanmean([r.get(f"cv%_{c}", np.nan) for c in RINGS])
        r["abserr%_avg"] = np.nanmean([r.get(f"abserr%_{c}", np.nan) for c in RINGS])
        rows.append(r)
    return pd.DataFrame(rows)


def ensemble_curve(ok, experiment="subsets", n_boot=400, seed=0):
    """Median of k runs (k = 1..K) by resampling the K runs of each model/video.
    -> SD of the k-median (how stable) and |error| vs tape (how accurate)."""
    rng = np.random.default_rng(seed)
    rows = []
    for (m, v), g in ok[ok.experiment == experiment].groupby(["model", "video"]):
        G = g[[f"girth_{c}cm" for c in RINGS]].values
        T = g[[f"tape_{c}cm" for c in RINGS]].values[0]
        K = len(G)
        for k in range(1, K + 1):
            meds = np.array([np.nanmedian(G[rng.choice(K, k, replace=True)], 0) for _ in range(n_boot)])   # bootstrap
            sd = np.nanstd(meds, 0, ddof=1)
            err = np.nanmean(np.abs(meds - T) / T * 100, 0)
            rows.append(dict(model=m, video=v, k=k, sd_avg_cm=np.nanmean(sd), abserr_pct=np.nanmean(err),
                             **{f"sd_{c}": s for c, s in zip(RINGS, sd)}))
    return pd.DataFrame(rows)


def refilm_stats(ok):
    """Same limb filmed >=2 times (videos ..._r1, _r2, ...). Per model and ring:
      - single-scan error from the nested design (SD_frames, SD_filming, SEM_1,
        MDC95_1, SEM_3/MDC95_3 for the 'average 3 runs' protocol) - works with ONE limb;
      - ICC (1,1 / 2,1 / 3,1) with analytic F CIs ONLY if >=2 limbs, computed on
        SINGLE runs (first frame sample of every video), never on averaged runs,
        so it describes what one clinical scan achieves;
      - agreement with the tape: bias and 95 % limits of agreement of single scans."""
    import p3_stats as st
    g = ok[ok.experiment == "refilm"].copy()
    g["rep_video"] = g.video.str.extract(r"_r(\d+)\.", expand=False)
    rows = []
    for m, gm in g.groupby("model"):
        for c in RINGS:
            col = f"girth_{c}cm"
            d = gm.dropna(subset=[col])
            if d.empty:
                continue
            r = dict(model=m, ring=c, limbs=d.limb_id.nunique(), videos=d.groupby("limb_id").rep_video.nunique().sum(),
                     runs=len(d), mean_cm=d[col].mean())
            try:
                r.update(st.single_scan_error(d, col, "limb_id", "rep_video"))
            except Exception:
                pass
            if f"tape_{c}cm" in d:
                e = d[col] - d[f"tape_{c}cm"]
                r.update(bias_cm=e.mean(), loa_low_cm=e.mean() - 1.96 * e.std(ddof=1), loa_high_cm=e.mean() + 1.96 * e.std(ddof=1))
            if r["limbs"] >= 2:
                first = d.sort_values("rep").groupby(["limb_id", "rep_video"]).head(1)
                Y = first.pivot_table(index="limb_id", columns="rep_video", values=col).values
                try:
                    s = st.summary(Y, unit="cm")
                    r.update({f"single_{kk}": vv for kk, vv in s.items()})
                    for kind in ("1,1", "2,1"):
                        lo, hi = st.icc_ci(Y, kind)
                        r[f"single_ICC_{kind.replace(',', '_')}_CI95"] = f"[{lo:.2f}, {hi:.2f}]"
                except (ValueError, ZeroDivisionError):
                    pass
            else:
                r["ICC_note"] = "ICC needs >=2 different limbs (between-person spread); only 1 limb filmed"
            rows.append(r)
    return pd.DataFrame(rows)


def cost_table(df):
    d = df[df["error"].isna()] if "error" in df else df
    return d.groupby(["model", "n_frames"]).agg(seconds=("seconds", "median"), peak_gpu_gb=("peak_gpu_gb", "max"),
                                                 wall_seconds=("wall_seconds", "median"), runs=("rep", "size")).reset_index()
