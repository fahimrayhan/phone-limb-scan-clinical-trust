#!/usr/bin/env python
"""
run_person3.py - one entry point for Colab (T4) and UPPMAX Pelle.

Examples
  # PALM: accuracy + repeatability + cost (resumable; re-run the same command after a disconnect)
  python run_person3.py palm --palm-root $PALM/subjects --mesh-root $PALM/meshes \
        --models vggt-omega da3-nested --subjects 20 --frames-per-subject 2 --out results

  # own videos: repeat videos x 3 frame samplings
  python run_person3.py own --videos videos/ --models vggt-omega da3-nested --out results

  # speed / memory sweep on one video
  python run_person3.py speed --video videos/P1_forearm_L_good_normal_r1.mp4 \
        --models vggt-omega da3-nested da3-large da3-base da3-small --out results

  # tables + figures from whatever is finished
  python run_person3.py analyse --out results --gt ground_truth.csv
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("palm")
    p.add_argument("--palm-root", required=True)
    p.add_argument("--mesh-root", default=None)
    p.add_argument("--models", nargs="+", default=["vggt", "vggt-omega", "da3-nested"])
    p.add_argument("--subjects", type=int, default=20)
    p.add_argument("--ids", nargs="*", help="optional: exact PALM subject ids (default: spread over all ids)")
    p.add_argument("--frames", type=int, nargs="*", help="exact frame numbers (default: random per subject)")
    p.add_argument("--background", choices=["original", "white", "both"], default="original")
    p.add_argument("--frames-per-subject", type=int, default=2)
    p.add_argument("--subset-sizes", type=int, nargs="+", default=[7, 5, 3])
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--out", default="results")

    o = sub.add_parser("own")
    o.add_argument("--videos", required=True)
    o.add_argument("--models", nargs="+", default=["vggt", "vggt-omega", "da3-nested"])
    o.add_argument("--n-frames", type=int, default=50)
    o.add_argument("--offsets", type=float, nargs="+", default=[0.0, 0.33, 0.66])
    o.add_argument("--only-repeats", action="store_true")
    o.add_argument("--out", default="results")

    s = sub.add_parser("speed")
    s.add_argument("--video", required=True)
    s.add_argument("--models", nargs="+", default=["vggt", "vggt-omega", "da3-nested", "da3-large", "da3-base", "da3-small"])
    s.add_argument("--frames", type=int, nargs="+", default=[8, 16, 32, 64, 100, 150, 200])
    s.add_argument("--trials", type=int, default=3)
    s.add_argument("--out", default="results")

    a = sub.add_parser("analyse")
    a.add_argument("--out", default="results")
    a.add_argument("--gt", default=None)

    i = sub.add_parser("inspect-palm")
    i.add_argument("--palm-root", required=True)
    i.add_argument("--mesh-root", default=None)

    args = ap.parse_args()
    os.makedirs(getattr(args, "out", "results"), exist_ok=True)

    if args.cmd == "palm":
        import p3_palm
        p3_palm.run_palm(args.models, args.palm_root, args.mesh_root, args.out,
                         max_subjects=args.subjects, frames_per_subject=args.frames_per_subject,
                         subset_sizes=tuple(args.subset_sizes), repeats=args.repeats,
                         ids=args.ids, frames=args.frames, background=args.background)
    elif args.cmd == "own":
        import p3_own
        p3_own.run_own_repeat(args.models, args.videos, args.out, n_frames=args.n_frames,
                              offsets=tuple(args.offsets), only_repeats=args.only_repeats)
    elif args.cmd == "speed":
        import p3_own
        p3_own.run_speed(args.models, args.video, args.out, frame_counts=tuple(args.frames),
                         trials=args.trials)
    elif args.cmd == "inspect-palm":
        import json, p3_palm
        dirs = p3_palm.find_subjects(args.palm_root)
        print(f"{len(dirs)} subjects found")
        for sid in list(dirs)[:3]:
            subj = p3_palm.PalmSubject(dirs[sid], os.path.join(args.mesh_root, sid) if args.mesh_root else None)
            print(json.dumps(subj.describe(), indent=1, default=str))
            if subj.scans:
                g = subj.gt_points(subj.frames[0])
                print("  GT hand points after mask crop:", None if g is None else len(g))
    elif args.cmd == "analyse":
        import pandas as pd
        pd.set_option("display.width", 200); pd.set_option("display.max_columns", 30)
        if os.path.exists(os.path.join(args.out, "palm_runs.csv")):
            import p3_palm
            for k, v in p3_palm.analyse_palm(args.out).items():
                print(f"\n=== PALM {k} ===\n{v}")
            p3_palm.plot_palm(args.out)
        if os.path.exists(os.path.join(args.out, "own_runs.csv")):
            import p3_own
            for k, v in p3_own.analyse_own(args.out, args.gt).items():
                print(f"\n=== OWN {k} ===\n{v}")
            p3_own.plot_own(args.out)
        if os.path.exists(os.path.join(args.out, "speed_runs.csv")):
            import p3_own
            p3_own.plot_speed(args.out)
        print(f"\nTables (*.csv) and figures (fig_*.png) are in {args.out}/")


if __name__ == "__main__":
    main()
