"""Check the own-video statistics on simulated numbers with KNOWN noise:
true limb volumes, + filming noise (new video) SD 15 mL, + model noise (other
frames of same video) SD 6 mL. variance_split should recover ~15 and ~6."""
import os, sys, shutil
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
import p3_own, p3_stats as st

OUT = os.path.join(HERE, "_own"); shutil.rmtree(OUT, ignore_errors=True); os.makedirs(OUT)
rng = np.random.default_rng(3)
rows = []
limbs = {f"P{p}_forearm_L_good_normal": v for p, v in zip(range(1, 31), rng.normal(900, 120, 30))}
for model, (sd_film, sd_model, bias) in {"vggt-omega": (15, 6, 20), "da3-nested": (25, 12, -10)}.items():
    for lid, v in limbs.items():
        for rep in (1, 2, 3):
            vid = v + bias + rng.normal(0, sd_film)
            for off in (0.0, 0.33, 0.66):
                rows.append(dict(model=model, scan_id=f"{lid}_r{rep}", limb_id=lid, rep=rep, offset=off,
                                 volume_ml=vid + rng.normal(0, sd_model), circ_10cm=24 + rng.normal(0, .3),
                                 seconds=3.0, peak_gpu_gb=9.0, wall_seconds=4.0))
pd.DataFrame(rows).to_csv(os.path.join(OUT, "own_runs.csv"), index=False)

# ground truth with repeated tape + water for 3 limbs
gt = pd.read_csv(os.path.join(os.path.dirname(HERE), "ground_truth_template.csv"))
gt = gt.iloc[:0]
for i, (lid, v) in enumerate(list(limbs.items())[:6]):
    r = {"scan_id": f"{lid}_r1", "person": f"P{i+1}", "limb": "forearm", "side": "L"}
    for d, c in zip((0, 5, 10, 15, 20), (17, 20, 23, 25, 27)):
        r[f"circ_{d}cm"] = c + rng.normal(0, .3); r[f"circ_{d}cm_rep2"] = c + rng.normal(0, .3); r[f"circ_{d}cm_rep3"] = c + rng.normal(0, .3)
    for k in (1, 2, 3):
        r[f"water_distal_ml_{k}"] = 400 + rng.normal(0, 5); r[f"water_proximal_ml_{k}"] = 400 + v + rng.normal(0, 5)
    gt = pd.concat([gt, pd.DataFrame([r])])
gt.to_csv(os.path.join(OUT, "gt.csv"), index=False)

out = p3_own.analyse_own(OUT, os.path.join(OUT, "gt.csv"))
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
for k, v in out.items():
    print(f"\n== {k}\n{v}")
sp = out["own_model_vs_filming"].set_index(["model", "measure"])
print("\nexpected vggt-omega film 15 / model 6 ; da3 film 25 / model 12")
p3_own.plot_own(OUT)
print(os.listdir(OUT))
