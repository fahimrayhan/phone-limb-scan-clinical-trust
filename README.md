# Can a clinic trust a phone-video limb scan?
### Repeatability, clinical readiness and cost of feed-forward 3D models for limb measurement

**Author:** Fahim Rayhan · MSc Image Analysis and Machine Learning, Uppsala University · 2026

---

## The question

A prosthetic socket is fitted from limb measurements, and weeks later the limb is scanned again to see whether it has shrunk or swollen. That only works if **two scans of an unchanged limb give the same answer**.

This project tests whether a phone video plus a pretrained feed-forward 3D model gives repeatable limb girths, whether that is good enough for clinical follow-up, and what each scan costs in time and GPU memory.

**Short answer:** not yet. The models repeat well on the same video, but filming the arm again moves the girth by 1.3–4.2 cm. Filming is the weak point, not the model.

<p align="center"><img src="figures/slide2_arm_vggt.gif" width="520" alt="Rotating 3D reconstruction of the forearm (VGGT) with the measured rings at 5, 10 and 15 cm"></p>
<p align="center"><i>My forearm reconstructed in 3D by VGGT from 20 phone frames, with the measured rings at 5, 10 and 15 cm.</i></p>

---

## Method

| Step | What happens |
|---|---|
| **Film** | The same forearm is filmed 3 separate times with a phone. A bank card (8.56 × 5.40 cm) is in view for scale; pen lines mark 5 cm and 15 cm from the wrist. Tape reference: 15 / 18 / 22 cm at the 5 / 10 / 15 cm rings. |
| **Reconstruct** | 20 evenly spaced frames go into a pretrained 3D model, which returns a coloured point cloud in one forward pass. No training or fine-tuning. |
| **Segment** | Geometry, not a network. The card corners set the scale; the two pen-line clicks define the arm axis. Only points in a 7 cm tube between 1 and 19 cm from the wrist are kept, which removes the hand, table and background. |
| **Clean** | Drop the 20 % least-confident points, remove statistical outliers (12 nearest neighbours), take a 6 mm slice at each ring and use a median-radius outline (36 directions). |
| **Measure** | Girth = length of the outline at 5, 10 and 15 cm. |
| **Quality check** | The 5 → 15 cm pen-line distance must come out as 10 cm ±15 %, otherwise the run is marked as failed. |

![Pipeline: input frame, 3D arm, measured cross-sections](figures/slide1_pipeline_vggt.png)
*Input frame with card and pen-line clicks → 3D arm → cross-sections. VGGT on video 1: 15.1 / 17.3 / 21.5 cm vs tape 15 / 18 / 22 cm.*

**Design:** 3 videos × 6 runs per video (different frame samples) × 4 models = **72 runs**, on an NVIDIA T4 (16 GB).

**Statistics:**
- **Frame-choice SD:** spread when the same video is re-run with different frames.
- **Filming SD:** spread between the three videos.
- **SEM** (error of one scan) = √(frames² + filming²).
- **MDC95** = 1.96 · √2 · SEM, the smallest change two scans can reliably detect.

ICC is implemented with analytic F-distribution confidence intervals, but it needs several people's limbs. With one arm it is reported as not available.

---

## Models (used off the shelf)

| Model | Checkpoint | Notes |
|---|---|---|
| VGGT | `facebook/VGGT-1B` | Alternating frame / global attention; camera head + dense head |
| VGGT-Omega | `facebook/VGGT-Omega` (`vggt_omega_1b_512.pt`, gated) | VGGT successor, DINOv3 backbone, single dense head |
| Pi3X | `yyfz233/Pi3X` | Permutation-equivariant, no reference frame |
| Depth Anything 3 | `depth-anything/DA3NESTED-GIANT-LARGE-1.1` | Depth + ray per pixel; run in ray-pose mode (`da3-nested-ray`) |

---

## Results (10 cm ring, tape 18 cm, 18 runs per model)

| Model | Re-run same video | Filmed again | One-scan error (SEM) | Smallest real change (MDC95) | Time / scan | GPU memory |
|---|---|---|---|---|---|---|
| **VGGT** | **0.3 cm** | 1.7 cm | **1.7 cm** | **4.7 cm** | **7.8 s** | 7.1 GB |
| VGGT-Omega | 2.0 cm | 1.3 cm | 2.4 cm | 6.7 cm | 8.5 s | **6.6 GB** |
| Pi3X | 1.1 cm | 4.5 cm | 4.6 cm | 12.8 cm | 13.1 s | 11.6 GB |
| DA3 | 0.7 cm | 2.2 cm | 2.3 cm | 6.4 cm | 9.9 s | 10.6 GB |

The Pi3X numbers include its 6 failed runs on video 2.

![Repeat-scan agreement at the 10 cm ring](figures/slide3_repeat_10cm.png)
*Each dot is one video of the same arm (median of 6 runs). If the method were repeatable, the dots would sit together on the dashed tape line.*

![Why the close-up video fails](figures/slide5_three_videos.png)
*Same arm, same model (VGGT), three videos. The close-up video 2 gives a dented cross-section, 3.6 cm too small.*

![Speed and GPU memory per scan](figures/slide4_cost.png)
*Time and peak GPU memory per scan (20 frames, NVIDIA T4).*

<details>
<summary>More detail: every run at every ring</summary>

![All runs at the 5, 10 and 15 cm rings](figures/fig5_refilm.png)
*Small dots = the 6 frame samples of one video, big dot = their median, dashed line = tape. Tight small dots mean frame choice matters little; big dots at different heights mean filming matters a lot.*

![Effect of the number of frames](figures/fig2_frame_count.png)
*Girth vs number of frames per run.*
</details>

**Findings**
1. **Re-running is stable; re-filming is not.** For VGGT, Pi3X and DA3 the error from filming again is 3–6× larger than the error from frame choice. VGGT-Omega is the exception: it is already unstable between re-runs of the same video.
2. **One close-up video breaks it.** Video 2 was filmed close-up, with the arm filling the frame and the card at the edge. It gives a dented cross-section that is 3.6 cm too small with VGGT, also reads low for DA3, and fails the quality check in all 6 Pi3X runs.
3. **Best model for repeatability:** VGGT (most repeatable and fastest, but reads 0.5–2 cm small). Between VGGT-Omega and DA3, DA3 is steadier, while VGGT-Omega is faster and about 40 % lighter on memory.
4. **Cost is not the barrier:** every model scans in under 15 s on one 16 GB GPU.
5. **Clinically:** two scans must differ by roughly 5–13 cm before a change is real, which is too coarse to follow a limb between visits. A filming routine is needed: fixed distance, whole limb and card in view, no close-ups.

**Limitations:** one arm, three videos (no ICC between people); the close-up explanation rests on one bad video; 20 frames per run was fixed because Pi3X and DA3 would not fit more on a 16 GB GPU.

---

## Repository structure

```
README.md                this page
figures/                 figures used in this README and in the slides
live_demo/               arm_3d_demo.html: interactive 3D arm (open in any browser, works offline)
github_files/
  person3/               pipeline code
    limbscan.py            video → frames → model → point cloud helpers
    p3_models.py           loaders for vggt, vggt-omega, pi3x, da3-* models
    p3_card.py             card scale, pen-line annotations, arm segmentation, girth measurement
    p3_video.py            experiments on own videos (refilm, frame count, frame choice), QC
    p3_stats.py            SEM, MDC95, ICC (+ analytic CIs), single-scan error
    p3_report.py           findings.md + report figures
    p3_slides.py           simple slide figures and rotating 3D GIF
    p3_palm.py, p3_own.py  PALM-dataset and earlier own-video experiments
    run_person3.py         command line for everything
    pelle/                 UPPMAX Pelle setup, data transfer and SLURM scripts
    tests/                 synthetic and mock pipeline tests
  person3_pelle.ipynb    notebook that runs the full study on Pelle (Jupyter, GPU node)
  annotations/           card corners and pen-line clicks per video (JSON)
  results/               video_runs.csv, report/, slides/
```

Videos, extracted frames and model weights are **not** included: they are personal or too large.

---

## How to run

1. **Environment:** Python 3.11, PyTorch with CUDA, numpy, opencv-python, pandas, scipy, matplotlib, huggingface_hub. Clone the model repos (`facebookresearch/vggt`, `facebookresearch/vggt-omega`, `yyfz/Pi3`, `bytedance-seed/depth-anything-3`) and make them importable.
2. **Weights:** the checkpoints above download from Hugging Face on first use. VGGT-Omega is gated: request access and log in with your own token (the notebook asks for it with `getpass`; never save it in a file).
3. **Data:** put your videos in `videos_refilm/` named `<name>_r1.mov`, `_r2`, `_r3`, and the matching annotation JSONs in `annotations/`.
4. **Paths:** in `person3_pelle.ipynb`, cell 1, change `B` and `FAH` to your own folders.
5. **Run** the notebook top to bottom on a GPU node, or use the command line:
   ```bash
   cd github_files/person3
   python run_person3.py video --videos ../videos_refilm --ann ../annotations \
          --models vggt pi3x vggt-omega da3-nested-ray --experiments refilm --out ../results
   python run_person3.py report --out ../results --ann ../annotations
   ```
   Runs are resumable: finished runs in `results/video_runs.csv` are skipped.

**Interactive demo:** open `live_demo/arm_3d_demo.html` in any browser (works offline). Drag to rotate; keys 1/2/3 switch videos, C shows the 10 cm cross-section.

**Note on OpenCV ≥ 5:** newer OpenCV builds auto-rotate phone videos to portrait. Annotations are made on raw landscape frames, so the code opens videos with `CAP_PROP_ORIENTATION_AUTO = 0` and stops with a clear error if the orientation does not match.

---

## References

- Wang, J., Chen, M., Karaev, N., Vedaldi, A., Rupprecht, C., Novotny, D. **VGGT: Visual Geometry Grounded Transformer.** CVPR 2025. arXiv:2503.11651
- Wang, J., Chen, M., Zhang, S., Karaev, N., Schönberger, J., Labatut, P., Bojanowski, P., Novotny, D., Vedaldi, A., Rupprecht, C. **VGGT-Ω.** CVPR 2026. arXiv:2605.15195
- Wang, Y., Zhou, J., Zhu, H., Chang, W., Zhou, Y., Li, Z., Chen, J., Pang, J., Shen, C., He, T. **π³: Permutation-Equivariant Visual Geometry Learning.** ICLR 2026. arXiv:2507.13347
- Lin, H., Chen, S., Liew, J. H., Chen, D. Y., et al. **Depth Anything 3: Recovering the Visual Space from Any Views.** ICLR 2026. arXiv:2511.10647

## Licence

Code: MIT (see `LICENSE`). Model weights are not included and are subject to their own licences (several are non-commercial research licences).

## Acknowledgements

Developed as part of a group project in 1MD049 Contemporary Methods for Visual Data Analysis, Uppsala University (Group H: Chidinma Deborah Ezeoke, Md Fahim, Jianwei (Alaric) Yang). This repository contains my part: clinical trust, repeatability and cost. Compute: UPPMAX (Pelle) and Google Colab.