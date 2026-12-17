"""
p3_report.py - figures + an automatic findings report for Person 3
=================================================================
make_report(out_dir, ann_dir) writes into <out_dir>/report/:
  fig1_single_run_spread.png   girth of every run vs the tape (E1)
  fig2_frame_count.png         spread and error vs number of frames (E2)
  fig3_frame_choice.png        spread and error per frame-selection strategy (E3)
  fig4_median_of_k.png         median of k runs: spread and error vs k (E4)
  fig5_refilm.png              same arm filmed 3x (E5, if available)
  fig6_cost.png                seconds and GPU memory vs frames per model
  fig7_3d_<model>.png          3D arm with the measured rings (one run, for slides)
  fig8_scale_bias.png          is the error a scale/bias problem? raw vs pen-line-rescaled girth (E6)
  tables/*.csv                 all numbers behind the figures
  findings.md                  plain-language summary with the key numbers
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import p3_video as pv

RINGS = pv.RINGS
COL = {}


def _c(m):
    if m not in COL:
        COL[m] = f"C{len(COL) % 10}"
    return COL[m]


def _save(fig, path):
    fig.tight_layout(); fig.savefig(path, dpi=170); plt.close(fig)
    return path


def fig_single_run(ok, rd):
    g = ok[ok.experiment == "subsets"]
    if g.empty:
        return None
    models = sorted(g.model.unique()); vids = sorted(g.video.unique())
    fig, axes = plt.subplots(len(vids), len(RINGS), figsize=(4.2 * len(RINGS), 3.4 * len(vids)), squeeze=False)
    for vi, v in enumerate(vids):
        for ri, r in enumerate(RINGS):
            ax = axes[vi, ri]
            for mi, m in enumerate(models):
                y = g[(g.video == v) & (g.model == m)][f"girth_{r}cm"].dropna()
                x = mi + np.random.default_rng(mi).uniform(-.15, .15, len(y))
                ax.scatter(x, y, s=22, color=_c(m), alpha=.85)
                if len(y):
                    ax.plot([mi - .3, mi + .3], [y.median()] * 2, color=_c(m), lw=2)
            t = g[g.video == v][f"tape_{r}cm"].dropna()
            if len(t):
                ax.axhline(t.iloc[0], ls="--", c="k", lw=1.2, label="tape")
                ax.axhspan(t.iloc[0] * 0.97, t.iloc[0] * 1.03, color="0.85", zorder=0, label="tape ±3%")
            ax.set_xticks(range(len(models))); ax.set_xticklabels(models, rotation=25, fontsize=8)
            ax.set_title(f"{v[:28]}\n{r} cm line", fontsize=9); ax.set_ylabel("girth (cm)")
            if vi == 0 and ri == 0:
                ax.legend(fontsize=7)
    fig.suptitle("Same video, different random 20-frame subsets: one dot = one run (bar = median)")
    return _save(fig, os.path.join(rd, "fig1_single_run_spread.png"))


def fig_count(ok, rd):
    g = ok[ok.experiment == "count"]
    if g.empty:
        return None
    t = pv.spread_table(g, ["model", "n_frames"])
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    for m, gm in t.groupby("model"):
        ax[0].plot(gm.n_frames, gm["cv%_avg"], "o-", color=_c(m), label=m)
        ax[1].plot(gm.n_frames, gm["abserr%_avg"], "o-", color=_c(m), label=m)
    ax[0].set(xlabel="frames per run", ylabel="run-to-run spread, CV (%)", title="Does more frames make it more stable?")
    ax[1].set(xlabel="frames per run", ylabel="|error| vs tape (%)", title="...or more accurate?")
    ax[0].legend(fontsize=8)
    t.to_csv(os.path.join(rd, "tables", "frame_count.csv"), index=False)
    return _save(fig, os.path.join(rd, "fig2_frame_count.png"))


def fig_strategy(ok, rd):
    g = ok[ok.experiment == "strategy"]
    if g.empty:
        return None
    t = pv.spread_table(g, ["model", "strategy"])
    order = [s for s in ("uniform", "random", "sharpest", "far", "spread") if s in set(t.strategy)]
    models = sorted(t.model.unique())
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
    w = 0.8 / len(models)
    for mi, m in enumerate(models):
        tm = t[t.model == m].set_index("strategy").reindex(order)
        x = np.arange(len(order)) + (mi - (len(models) - 1) / 2) * w
        ax[0].bar(x, tm["cv%_avg"], w, color=_c(m), label=m)
        ax[1].bar(x, tm["abserr%_avg"], w, color=_c(m), label=m)
    for a, yl, ti in ((ax[0], "run-to-run spread, CV (%)", "Stability per frame choice (20 frames)"),
                      (ax[1], "|error| vs tape (%)", "Accuracy per frame choice")):
        a.set_xticks(range(len(order))); a.set_xticklabels(order); a.set(ylabel=yl, title=ti)
    ax[0].legend(fontsize=8)
    t.to_csv(os.path.join(rd, "tables", "frame_choice.csv"), index=False)
    return _save(fig, os.path.join(rd, "fig3_frame_choice.png"))


def fig_ensemble(ok, rd):
    e = pv.ensemble_curve(ok)
    if e.empty:
        return None, e
    s = e.groupby(["model", "k"])[["sd_avg_cm", "abserr_pct"]].mean().reset_index()
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    for m, gm in s.groupby("model"):
        ax[0].plot(gm.k, gm.sd_avg_cm * 10, "o-", color=_c(m), label=m)
        ax[1].plot(gm.k, gm.abserr_pct, "o-", color=_c(m), label=m)
    ax[0].set(xlabel="k = number of runs, take the median", ylabel="spread of the result (mm, SD)",
              title="Median of k runs: how stable?")
    ax[1].set(xlabel="k", ylabel="|error| vs tape (%)", title="Median of k runs: how accurate?")
    ax[0].legend(fontsize=8)
    s.to_csv(os.path.join(rd, "tables", "median_of_k.csv"), index=False)
    return _save(fig, os.path.join(rd, "fig4_median_of_k.png")), s


def fig_refilm(ok, rd):
    g = ok[ok.experiment == "refilm"]
    if g.empty:
        return None, None
    st = pv.refilm_stats(ok)
    st.to_csv(os.path.join(rd, "tables", "refilm_stats.csv"), index=False)
    limbs = sorted(g.limb_id.unique()); models = sorted(g.model.unique())
    fig, axes = plt.subplots(1, len(RINGS), figsize=(4.4 * len(RINGS), 3.8), squeeze=False)
    for ri, r in enumerate(RINGS):
        ax = axes[0, ri]
        for mi, m in enumerate(models):
            for li, l in enumerate(limbs):
                gl = g[(g.model == m) & (g.limb_id == l)]
                x0 = li + (mi - (len(models) - 1) / 2) * 0.25
                vids = sorted(gl.video.unique())
                for vi, vname in enumerate(vids):                     # one column of dots per video
                    gv = gl[gl.video == vname][f"girth_{r}cm"].dropna()
                    xv = x0 + (vi - (len(vids) - 1) / 2) * 0.06
                    ax.scatter(np.full(len(gv), xv), gv, s=10, alpha=.45, color=_c(m))
                    if len(gv):
                        ax.scatter([xv], [gv.median()], s=46, color=_c(m), edgecolor="white", lw=1,
                                   label=m if (li == 0 and vi == 0) else None)
            for li, l in enumerate(limbs):
                tp = g[g.limb_id == l][f"tape_{r}cm"].dropna()
                if len(tp):
                    ax.plot([li - .45, li + .45], [tp.iloc[0]] * 2, "k--", lw=1)
        ax.set_xticks(range(len(limbs))); ax.set_xticklabels(limbs, rotation=25, fontsize=8)
        ax.set(title=f"{r} cm line", ylabel="girth (cm)")
    axes[0, 0].legend(fontsize=7)
    fig.suptitle("Same arm filmed 3 times: each column = one video (small dots = 6 frame samples, big = median), dashed = tape")
    return _save(fig, os.path.join(rd, "fig5_refilm.png")), st


def fig_cost(df, rd):
    c = pv.cost_table(df)
    if c.empty:
        return None, c
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    for m, gm in c.groupby("model"):
        gm = gm.sort_values("n_frames")
        ax[0].plot(gm.n_frames + 1, gm.seconds, "o-", color=_c(m), label=m)
        ax[1].plot(gm.n_frames + 1, gm.peak_gpu_gb, "o-", color=_c(m), label=m)
    ax[1].axhline(15.0, ls="--", c="gray"); ax[1].text(ax[1].get_xlim()[0], 15.2, "T4 usable ~15 GB", fontsize=8, color="gray")
    ax[0].set(xlabel="frames per run (incl. anchor)", ylabel="seconds (median)", title="Speed")
    ax[1].set(xlabel="frames per run (incl. anchor)", ylabel="peak GPU memory (GB)", title="Memory")
    ax[0].legend(fontsize=8)
    c.to_csv(os.path.join(rd, "tables", "cost.csv"), index=False)
    return _save(fig, os.path.join(rd, "fig6_cost.png")), c


def fig_3d(geo, row, title, path):
    """Side and top view of the arm points near the rings, with the measured outlines."""
    P, r5, a, u, v, L = geo["P"], geo["r5"], geo["a"], geo["u"], geo["v"], geo["L"]
    rel = P - r5
    t, x, y = rel @ a, rel @ u, rel @ v
    sel = np.random.default_rng(0).choice(len(P), min(len(P), 25000), replace=False)
    fig, ax = plt.subplots(1, 2, figsize=(9, 5))
    ax[0].scatter(x[sel] * 100, t[sel] * 100 + 5, s=.3, c="#b07850")
    for rc in RINGS:
        z = (rc - 5) / 100 * (L / 0.10)
        ax[0].axhline(z * 100 + 5, color="#1f5bd6", lw=1)
        ax[0].text(ax[0].get_xlim()[1] if False else 6, z * 100 + 5.3, f"{rc} cm: {row.get(f'girth_{rc}cm', np.nan):.1f} cm", fontsize=8, color="#1f5bd6")
    ax[0].set(xlabel="cm", ylabel="cm from wrist", title="side view"); ax[0].set_aspect("equal")
    for rc in RINGS:
        z = (rc - 5) / 100 * (L / 0.10)
        s_ = np.abs(t - z) < 0.003
        ax[1].scatter(x[s_] * 100, y[s_] * 100, s=1, label=f"{rc} cm")
    ax[1].set(xlabel="cm", ylabel="cm", title="cross-sections"); ax[1].set_aspect("equal"); ax[1].legend(fontsize=7, markerscale=8)
    fig.suptitle(title, fontsize=10)
    return _save(fig, path)


def scale_bias_table(ok):
    """E6: is the girth error mostly a scale error?  Every run also measures the
    5->15 cm pen-line distance (ring_check_cm, true value 10 cm).  Rescaling the
    girths by 10/ring_check uses that as a second, independent ruler.  Compare
    bias (median signed error), spread (CV) and |error| raw vs rescaled."""
    g = ok[ok.ring_check_cm.between(3, 30)].copy() if "ring_check_cm" in ok else ok.iloc[:0]
    rows = []
    for m, gm in g.groupby("model"):
        f = 10.0 / gm.ring_check_cm
        r = {"model": m, "runs": len(gm), "ring_check_median_cm": gm.ring_check_cm.median(),
             "ring_check_sd_cm": gm.ring_check_cm.std(ddof=1)}
        for kind, mult in (("raw", 1.0), ("rescaled", f)):
            e, cv, ae = [], [], []
            for c in RINGS:
                x = gm[f"girth_{c}cm"] * mult; t = gm[f"tape_{c}cm"]
                if x.notna().sum() < 2:
                    continue
                e.append((100 * (x - t) / t).median()); ae.append((100 * (x - t) / t).abs().mean())
                cv.append(100 * x.std(ddof=1) / x.mean())
            r[f"bias%_{kind}"] = np.nanmean(e) if e else np.nan
            r[f"cv%_{kind}"] = np.nanmean(cv) if cv else np.nan
            r[f"abserr%_{kind}"] = np.nanmean(ae) if ae else np.nan
        er = gm[[f"errpct_{c}cm" for c in RINGS]].mean(1)
        r["corr_ringcheck_vs_err"] = np.corrcoef(gm.ring_check_cm, er)[0, 1] if len(gm) > 2 and er.notna().all() else np.nan
        rows.append(r)
    return pd.DataFrame(rows)


def fig_scale_bias(ok, rd):
    t = scale_bias_table(ok)
    if t.empty:
        return None, t
    g = ok[ok.ring_check_cm.between(3, 30)]
    models = list(t.model)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
    for m in models:
        gm = g[g.model == m]
        er = gm[[f"errpct_{c}cm" for c in RINGS]].mean(1)
        ax[0].scatter(gm.ring_check_cm, er, s=16, alpha=.7, color=_c(m), label=m)
    ax[0].axvline(10, c="k", ls="--", lw=1); ax[0].axhline(0, c="k", ls="--", lw=1)
    ax[0].set(xlabel="measured 5->15 cm pen-line distance (cm, true 10)", ylabel="mean girth error vs tape (%)",
              title="Run-to-run scale drift explains the error?"); ax[0].legend(fontsize=8)
    x = np.arange(len(models)); w = .38
    for j, (k, lab) in enumerate((("raw", "card scale only"), ("rescaled", "x 10/ring_check"))):
        ax[1].bar(x + (j - .5) * w, t[f"cv%_{k}"], w, label=lab, color=["0.55", "C2"][j])
        ax[2].bar(x + (j - .5) * w, t[f"bias%_{k}"], w, label=lab, color=["0.55", "C2"][j])
    ax[1].set(xticks=x, xticklabels=models, ylabel="spread across runs, CV (%)", title="Repeatability: raw vs rescaled")
    ax[2].axhline(0, c="k", lw=1)
    ax[2].set(xticks=x, xticklabels=models, ylabel="median signed error vs tape (%)", title="Bias: raw vs rescaled")
    for a in ax[1:]:
        a.tick_params(axis="x", rotation=20); a.legend(fontsize=8)
    return _save(fig, os.path.join(rd, "fig8_scale_bias.png")), t


def _fmt(x, d=1):
    return "n/a" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{d}f}"


def make_report(out_dir, ann_dir):
    rd = os.path.join(out_dir, "report"); os.makedirs(os.path.join(rd, "tables"), exist_ok=True)
    df, ok = pv.load_runs(out_dir, ann_dir)
    figs = {"single_run": fig_single_run(ok, rd), "count": fig_count(ok, rd), "strategy": fig_strategy(ok, rd)}
    figs["ensemble"], ens = fig_ensemble(ok, rd)
    figs["refilm"], refilm = fig_refilm(ok, rd)
    figs["cost"], cost = fig_cost(df, rd)
    figs["scale_bias"], sb = fig_scale_bias(ok, rd)

    L = ["# Person 3 findings: can a clinic trust one scan?", "",
         f"Runs: {len(df)} total, {len(ok)} succeeded, {len(df) - len(ok)} failed. "
         f"Models: {', '.join(sorted(ok.model.unique()))}. Videos: {', '.join(sorted(ok.video.unique()))}.", ""]
    s1 = pv.spread_table(ok[ok.experiment == "subsets"], ["model"]) if (ok.experiment == "subsets").any() else pd.DataFrame()
    if len(s1):
        s1.to_csv(os.path.join(rd, "tables", "single_run_spread.csv"), index=False)
        L += ["## 1. One run is not reliable (same video, random 20-frame subsets)", "",
              "| model | runs | spread CV % | worst range 5/10/15 cm (cm) | mean abs error vs tape % |", "|---|---|---|---|---|"]
        for _, r in s1.iterrows():
            L.append(f"| {r.model} | {r.runs} | {_fmt(r['cv%_avg'])} | "
                     f"{_fmt(r.get('range_5'))} / {_fmt(r.get('range_10'))} / {_fmt(r.get('range_15'))} | {_fmt(r['abserr%_avg'])} |")
        b = s1.sort_values("cv%_avg").iloc[0]
        L += ["", f"Most stable: **{b.model}** (CV {_fmt(b['cv%_avg'])} %). "
              f"Compare the range with the tape-measure repeatability in section 5 (human baseline).", ""]
    if (ok.experiment == "count").any():
        t = pd.read_csv(os.path.join(rd, "tables", "frame_count.csv"))
        L += ["## 2. Number of frames", ""]
        for m, gm in t.groupby("model"):
            best = gm.sort_values("abserr%_avg").iloc[0]
            L.append(f"- {m}: most accurate at **{int(best.n_frames)} frames** ({_fmt(best['abserr%_avg'])} % error); "
                     f"spread goes from {_fmt(gm.sort_values('n_frames')['cv%_avg'].iloc[0])} % (fewest) to "
                     f"{_fmt(gm.sort_values('n_frames')['cv%_avg'].iloc[-1])} % (most) CV.")
        L.append("")
    if (ok.experiment == "strategy").any():
        t = pd.read_csv(os.path.join(rd, "tables", "frame_choice.csv"))
        L += ["## 3. Which frames, not how many", ""]
        for m, gm in t.groupby("model"):
            b, w = gm.sort_values("abserr%_avg").iloc[0], gm.sort_values("abserr%_avg").iloc[-1]
            L.append(f"- {m}: best choice **{b.strategy}** ({_fmt(b['abserr%_avg'])} % error, CV {_fmt(b['cv%_avg'])} %), "
                     f"worst **{w.strategy}** ({_fmt(w['abserr%_avg'])} %, CV {_fmt(w['cv%_avg'])} %).")
        L += ["", "'far' = a quick first pass finds where the camera was and drops the 30 % closest frames (close-ups); "
              "'spread' = frames chosen evenly all around the arm.", ""]
    if ens is not None and len(ens):
        L += ["## 4. Fix: take the median of several runs", ""]
        for m, gm in ens.groupby("model"):
            g1, gk = gm[gm.k == 1].iloc[0], gm[gm.k == gm.k.max()].iloc[0]
            L.append(f"- {m}: spread {_fmt(g1.sd_avg_cm * 10)} mm (1 run) -> {_fmt(gk.sd_avg_cm * 10)} mm "
                     f"(median of {int(gk.k)}); error {_fmt(g1.abserr_pct)} % -> {_fmt(gk.abserr_pct)} %.")
        L += ["", "The spread between the k runs is also a free uncertainty bar: a video whose runs disagree "
              "a lot should be filmed again.", ""]
    if refilm is not None and len(refilm):
        L += ["## 5. Filming the same arm again (what ONE clinical scan achieves)", "",
              "Nested design: limb > video (refilm) > frame sample (model run). SD_frames = same video, different "
              "frames; SD_filming = extra spread between videos; SEM_1 = sqrt(SD_frames^2 + SD_filming^2) = error of a "
              "single scan; MDC95_1 = 1.96*sqrt(2)*SEM_1 = smallest change between two single scans that is not noise; "
              "SEM_3 = protocol 'average 3 runs per video'. Bias/LoA = single scans vs tape (95 % limits of agreement).", "",
              "| model | ring | videos | runs | SD_frames | SD_filming | SEM_1 | MDC95_1 | SEM_3 | bias vs tape | 95 % LoA |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for _, r in refilm.iterrows():
            L.append(f"| {r.model} | {r.ring} | {r.get('videos')} | {r.get('runs')} | {_fmt(r.get('SD_frames'), 2)} | "
                     f"{_fmt(r.get('SD_filming'), 2)} | {_fmt(r.get('SEM_1'), 2)} | {_fmt(r.get('MDC95_1'), 2)} | "
                     f"{_fmt(r.get('SEM_3'), 2)} | {_fmt(r.get('bias_cm'), 2)} | "
                     f"[{_fmt(r.get('loa_low_cm'), 1)}, {_fmt(r.get('loa_high_cm'), 1)}] |")
        L.append("")
        if "single_ICC_2_1" in refilm:
            L += ["ICC on SINGLE runs (first frame sample of each video), analytic F 95 % CI:", "",
                  "| model | ring | limbs | ICC(1,1) [CI] | ICC(2,1) [CI] |", "|---|---|---|---|---|"]
            for _, r in refilm.dropna(subset=["single_ICC_2_1"]).iterrows():
                L.append(f"| {r.model} | {r.ring} | {r.limbs} | {_fmt(r.single_ICC_1_1, 2)} {r.get('single_ICC_1_1_CI95', '')} | "
                         f"{_fmt(r.single_ICC_2_1, 2)} {r.get('single_ICC_2_1_CI95', '')} |")
            L.append("")
        else:
            L += ["ICC is not reported: it needs at least 2 different limbs (it compares the spread between people "
                  "with the measurement error). With one limb, SEM and MDC are the correct repeatability measures.", ""]
        L += ["Units: cm of girth. Uncertainty: SD_filming rests on few videos (df_filming in tables/refilm_stats.csv), "
              "so treat it as an estimate, not a precise value.", ""]
    if cost is not None and len(cost):
        L += ["## 6. Cost (this GPU)", ""]
        for m, gm in cost.groupby("model"):
            g20 = gm.iloc[(gm.n_frames - 20).abs().argsort()[:1]].iloc[0]
            L.append(f"- {m}: {_fmt(g20.seconds)} s and {_fmt(g20.peak_gpu_gb)} GB at ~{int(g20.n_frames)} frames; "
                     f"max {_fmt(gm.peak_gpu_gb.max())} GB at {int(gm.n_frames.max())} frames.")
        L.append("")
    if sb is not None and len(sb):
        sb.to_csv(os.path.join(rd, "tables", "scale_bias.csv"), index=False)
        L += ["## 7. Deeper: is the error a scale problem? (second ruler = the 10 cm between the pen lines)", "",
              "| model | runs | 5->15 cm measured (median, SD) | bias raw -> rescaled % | CV raw -> rescaled % | abs err raw -> rescaled % | corr(ring_check, error) |",
              "|---|---|---|---|---|---|---|"]
        for _, r in sb.iterrows():
            L.append(f"| {r.model} | {r.runs} | {_fmt(r.ring_check_median_cm, 2)} cm, SD {_fmt(r.ring_check_sd_cm, 2)} | "
                     f"{_fmt(r['bias%_raw'])} -> {_fmt(r['bias%_rescaled'])} | {_fmt(r['cv%_raw'])} -> {_fmt(r['cv%_rescaled'])} | "
                     f"{_fmt(r['abserr%_raw'])} -> {_fmt(r['abserr%_rescaled'])} | {_fmt(r.corr_ringcheck_vs_err, 2)} |")
        L += ["", "If rescaling shrinks the spread, much of the run-to-run variation is the scale drifting between runs "
              "(the card is small and far from the arm). If a bias remains after rescaling, the shape itself is wrong "
              "(e.g. 'ghost' double surfaces or the hidden underside of the arm), not just the size.", ""]
    chk = ok[["model", "ring_check_cm", "card_aspect_err_pct", "map_check"]].groupby("model").agg(
        ring_check_cm=("ring_check_cm", "median"), card_aspect_err_pct=("card_aspect_err_pct", "median"),
        map_check=("map_check", "min")) if "map_check" in ok else None
    if chk is not None:
        L += ["## Sanity checks", "", "ring_check should be ~10.0 cm (distance between the 5 and 15 cm clicks after "
              "scaling from the card); card_aspect_err should be near 0 %; map_check near 1.0.", ""]
        for m, r in chk.iterrows():
            L.append(f"- {m}: ring_check {_fmt(r.ring_check_cm)} cm, card shape error {_fmt(r.card_aspect_err_pct)} %, map_check {_fmt(r.map_check, 2)}")
        L.append("")
    L += ["## Figures", ""] + [f"- {os.path.basename(p)}" for p in figs.values() if p]
    open(os.path.join(rd, "findings.md"), "w").write("\n".join(L))
    return rd, figs
