"""
p3_stats.py - repeatability statistics for Person 3 ("Can a clinic trust it twice?")

All functions take a matrix  Y  of shape (n_subjects, k_repeats):
one row per limb/hand, one column per repeated scan of that same limb.

  CV%    : within-subject SD / mean, averaged over subjects (easy to explain)
  ICC    : intraclass correlation (Shrout & Fleiss 1979). 1.0 = perfect.
           ICC(2,1) absolute agreement is the usual test-retest choice.
           Rough guide (Koo & Li 2016): <0.5 poor, 0.5-0.75 moderate,
           0.75-0.9 good, >0.9 excellent.
  SEM    : standard error of measurement = within-subject SD (same unit as Y)
  MDC95  : minimal detectable change = 1.96 * sqrt(2) * SEM
           "a change smaller than this between two scans could just be noise"
"""
from __future__ import annotations

import numpy as np


def _clean(Y):
    Y = np.asarray(Y, float)
    Y = Y[np.all(np.isfinite(Y), axis=1)]           # complete rows only
    if Y.shape[0] < 2 or Y.shape[1] < 2:
        raise ValueError("need >=2 subjects with >=2 complete repeats")
    return Y


def anova_parts(Y):
    Y = _clean(Y)
    n, k = Y.shape
    grand = Y.mean()
    ss_rows = k * ((Y.mean(1) - grand) ** 2).sum()        # between subjects
    ss_cols = n * ((Y.mean(0) - grand) ** 2).sum()        # between repeats (sessions)
    ss_tot = ((Y - grand) ** 2).sum()
    ss_err = ss_tot - ss_rows - ss_cols
    ms_r = ss_rows / (n - 1)
    ms_c = ss_cols / (k - 1)
    ms_e = ss_err / ((n - 1) * (k - 1))
    ms_w = (ss_cols + ss_err) / (n * (k - 1))            # within-subject
    return n, k, ms_r, ms_c, ms_e, ms_w


def icc(Y, kind="2,1"):
    n, k, ms_r, ms_c, ms_e, ms_w = anova_parts(Y)
    if kind == "1,1":
        return (ms_r - ms_w) / (ms_r + (k - 1) * ms_w)
    if kind == "2,1":   # two-way random, absolute agreement, single measure
        return (ms_r - ms_e) / (ms_r + (k - 1) * ms_e + k * (ms_c - ms_e) / n)
    if kind == "3,1":   # two-way mixed, consistency, single measure
        return (ms_r - ms_e) / (ms_r + (k - 1) * ms_e)
    raise ValueError(kind)


def sem(Y):
    """Within-subject SD (pooled)."""
    Y = _clean(Y)
    return float(np.sqrt(np.mean(np.var(Y, axis=1, ddof=1))))


def mdc95(Y):
    return 1.96 * np.sqrt(2) * sem(Y)


def cv_pct(Y):
    Y = _clean(Y)
    return float(np.mean(np.std(Y, axis=1, ddof=1) / np.abs(Y.mean(1))) * 100)


def summary(Y, unit=""):
    Y = _clean(Y)
    return {"n_subjects": Y.shape[0], "k_repeats": Y.shape[1],
            "mean": float(Y.mean()), "CV_pct": cv_pct(Y),
            "ICC_1_1": float(icc(Y, "1,1")), "ICC_2_1": float(icc(Y, "2,1")), "ICC_3_1": float(icc(Y, "3,1")),
            f"SEM{('_' + unit) if unit else ''}": sem(Y),
            f"MDC95{('_' + unit) if unit else ''}": mdc95(Y)}


def icc_ci(Y, kind="2,1", alpha=0.05):
    """Analytic F-distribution confidence interval for the ICC
    (Shrout & Fleiss 1979; McGraw & Wong 1996 for ICC(2,1)).
    Preferred over the bootstrap for small n: resampling 3-6 subjects with
    replacement duplicates subjects and distorts the between-subject variance."""
    from scipy.stats import f as F
    n, k, ms_r, ms_c, ms_e, ms_w = anova_parts(Y)
    q = 1 - alpha / 2
    if kind in ("1,1", "3,1"):
        ms_x, df2 = (ms_w, n * (k - 1)) if kind == "1,1" else (ms_e, (n - 1) * (k - 1))
        f0 = ms_r / ms_x
        fl, fu = f0 / F.ppf(q, n - 1, df2), f0 * F.ppf(q, df2, n - 1)
        return float((fl - 1) / (fl + k - 1)), float((fu - 1) / (fu + k - 1))
    if kind == "2,1":
        r = icc(Y, "2,1")
        a = k * r / (n * (1 - r)); b = 1 + k * r * (n - 1) / (n * (1 - r))
        v = (a * ms_c + b * ms_e) ** 2 / ((a * ms_c) ** 2 / (k - 1) + (b * ms_e) ** 2 / ((n - 1) * (k - 1)))
        fs, fi = F.ppf(q, n - 1, v), F.ppf(q, v, n - 1)
        lo = n * (ms_r - fs * ms_e) / (fs * (k * ms_c + (k * n - k - n) * ms_e) + n * ms_r)
        hi = n * (fi * ms_r - ms_e) / (k * ms_c + (k * n - k - n) * ms_e + n * fi * ms_r)
        return float(lo), float(hi)
    raise ValueError(kind)


def single_scan_error(df, value, limb_col, video_col, k_runs=(1, 3)):
    """Measurement error of ONE clinical scan (one video, one model run), from a
    nested design: limb > video (refilm) > frame sample (model run).
      SD_frames  : same video, different frame samples
      SD_filming : different videos of the same limb (beyond frame noise)
      SEM_1      : sqrt(SD_frames^2 + SD_filming^2)  = error of a single scan
      MDC95_1    : 1.96 * sqrt(2) * SEM_1  = smallest real change between two single scans
      SEM_k      : protocol 'average k runs per video' -> sqrt(SD_frames^2/k + SD_filming^2)
    Works with ONE limb (no ICC needed). Degrees of freedom are reported because
    with few videos the filming SD is itself uncertain."""
    vs = variance_split(df, value, limb_col, video_col)
    d = df.dropna(subset=[value])
    g = d.groupby([limb_col, video_col])[value]
    out = {"SD_frames": vs["SD_model"], "SD_filming": vs["SD_filming"],
           "df_frames": int((g.size() - 1).sum()), "df_filming": int((d.groupby(limb_col)[video_col].nunique() - 1).sum())}
    for kk in k_runs:
        sem_k = float(np.sqrt(vs["SD_model"] ** 2 / kk + vs["SD_filming"] ** 2))
        out[f"SEM_{kk}"] = sem_k
        out[f"MDC95_{kk}"] = 1.96 * np.sqrt(2) * sem_k
    return out


def icc_bootstrap_ci(Y, kind="2,1", n_boot=2000, seed=0):
    """95% CI by resampling subjects. NOT recommended for n < ~10 subjects:
    resampling with replacement duplicates subjects and biases the
    between-subject variance - use icc_ci() (analytic F interval) instead."""
    Y = _clean(Y)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(Y), len(Y))
        try:
            vals.append(icc(Y[idx], kind))
        except (ValueError, ZeroDivisionError, FloatingPointError):
            pass
    vals = np.array([v for v in vals if np.isfinite(v)])
    return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))) if len(vals) else (np.nan, np.nan)


def variance_split(df, value, limb_col, video_col):
    """Split the spread of value into
         'model'  : same video, different frame samples  (model instability)
         'filming': different videos of the same limb     (operator / filming)
    df must have several rows per (limb, video) - one per frame sample.
    Returns SDs in the unit of value."""
    import pandas as pd
    d = df.dropna(subset=[value])
    within_video = d.groupby([limb_col, video_col])[value].var(ddof=1)
    sd_model = float(np.sqrt(within_video.mean()))
    video_means = d.groupby([limb_col, video_col])[value].mean().reset_index()
    between = video_means.groupby(limb_col)[value].var(ddof=1)
    sd_film = float(np.sqrt(max(between.mean() - within_video.mean()
                                / d.groupby([limb_col, video_col]).size().mean(), 0)))
    return {"SD_model": sd_model, "SD_filming": sd_film,
            "SD_total": float(np.sqrt(sd_model ** 2 + sd_film ** 2))}
