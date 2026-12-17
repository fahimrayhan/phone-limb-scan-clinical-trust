"""
p3_models.py - one place to load/run every model we compare, so all
experiments (PALM, own videos, speed) treat the models identically.

Names you can use on the command line:
  vggt-omega   VGGT-Omega 1B (512)           needs HF access + HF_TOKEN
  vggt         original VGGT-1B              fallback if Omega access is slow
  da3-nested   DA3 Nested Giant-Large 1.1    (also predicts metric size)
  da3-giant    DA3 Giant 1.1
  da3-large    DA3 Large 1.1
  da3-base     DA3 Base
  da3-small    DA3 Small
  da3-nested-ray  DA3 Nested with use_ray_pose=True (Debb's fix for video)
  pi3x         Pi3X - no fixed reference view (yyfz233/Pi3X); predicts metric size
  mapanything  MapAnything (facebook/map-anything) - metric; can take intrinsics
"""
from __future__ import annotations

import gc
import os

import numpy as np

import limbscan as ls

DA3_IDS = {
    "da3-nested": "depth-anything/DA3NESTED-GIANT-LARGE-1.1",
    "da3-giant": "depth-anything/DA3-GIANT-1.1",
    "da3-large": "depth-anything/DA3-LARGE-1.1",
    "da3-base": "depth-anything/DA3-BASE",
    "da3-small": "depth-anything/DA3-SMALL",
}
METRIC_MODELS = {"da3-nested", "da3-nested-ray", "pi3x", "mapanything"}   # models that claim real-world size


def _fp16_on_old_gpus():
    """T4 (compute 7.5) has no real bf16. Newer PyTorch may still report
    is_bf16_supported()=True (emulation), which makes VGGT-Omega very slow.
    Force fp16 there; L40s/H100 keep bf16."""
    try:
        import torch
        if torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] < 8:
            torch.cuda.is_bf16_supported = lambda *a, **k: False
    except Exception:
        pass


def vggt_omega_ckpt():
    p = os.environ.get("VGGT_OMEGA_CKPT")
    if p and os.path.exists(p):
        return p
    from huggingface_hub import hf_hub_download
    return hf_hub_download("facebook/VGGT-Omega", "vggt_omega_1b_512.pt",
                           token=os.environ.get("HF_TOKEN"))


class Runner:
    """runner(image_paths, ordered=True) -> ls.Recon ; runner.unload() frees GPU."""

    def __init__(self, name: str):
        self.name = name
        _fp16_on_old_gpus()
        if name == "vggt-omega":
            self.model = ls.load_vggt_omega(vggt_omega_ckpt())
        elif name == "vggt":
            from vggt.models.vggt import VGGT
            self.model = VGGT.from_pretrained("facebook/VGGT-1B").to("cuda").eval()
        elif name in DA3_IDS:
            self.model = ls.load_da3(DA3_IDS[name])
        elif name == "da3-nested-ray":
            self.model = ls.load_da3(DA3_IDS["da3-nested"])
        elif name == "pi3x":
            from pi3.models.pi3x import Pi3X
            self.model = Pi3X.from_pretrained("yyfz233/Pi3X").eval()
            self.model.disable_multimodal()          # images only (saves memory)
            self.model = self.model.to("cuda")
        elif name == "mapanything":
            from mapanything.models import MapAnything
            self.model = MapAnything.from_pretrained(
                os.environ.get("MAPANYTHING_ID", "facebook/map-anything")).to("cuda").eval()
        else:
            raise ValueError(f"unknown model {name}")

    def __call__(self, paths, ordered=True, **kw):
        if self.name == "vggt-omega":
            r = ls.run_vggt_omega(self.model, paths, mode=kw.get("mode", "balanced"))
        elif self.name == "vggt":
            r = self._run_vggt(paths)
        elif self.name == "pi3x":
            r = self._run_pi3x(paths)
        elif self.name == "mapanything":
            r = self._run_mapanything(paths)
        elif self.name == "da3-nested-ray":
            r = ls.run_da3(self.model, paths, process_res=kw.get("process_res", 504), name=self.name,
                           ref_view_strategy="middle" if ordered else "saddle_balanced", use_ray_pose=True)
        else:
            r = ls.run_da3(self.model, paths, process_res=kw.get("process_res", 504),
                           name=self.name,
                           ref_view_strategy="middle" if ordered else "saddle_balanced")
        r.model = self.name
        return r

    def _run_vggt(self, paths):
        import torch
        from vggt.utils.load_fn import load_and_preprocess_images
        from vggt.utils.pose_enc import pose_encoding_to_extri_intri
        imgs = load_and_preprocess_images(paths).to("cuda")
        t0 = ls._gpu_timer_start()
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        with torch.inference_mode(), torch.autocast("cuda", dtype=dtype):
            pred = self.model(imgs)
        extr, intr = pose_encoding_to_extri_intri(pred["pose_enc"], imgs.shape[-2:])
        secs, peak = ls._gpu_timer_stop(t0)
        f = lambda x: x.detach().float().cpu().numpy()[0]
        im = (imgs.permute(0, 2, 3, 1).cpu().numpy() * 255).astype(np.uint8)
        return ls.Recon(im, f(pred["depth"])[..., 0], f(pred["depth_conf"]),
                        f(extr)[:, :3, :4], f(intr), seconds=secs, peak_gb=peak)

    @staticmethod
    def _pi3_load(paths, pixel_limit=255000):
        """Same sizing rule as Pi3's own loader: all frames resized (no crop) to
        a multiple of 14 under a pixel budget."""
        import math, torch
        from PIL import Image
        ims = [Image.open(p).convert("RGB") for p in paths]
        W0, H0 = ims[0].size
        sc = math.sqrt(pixel_limit / (W0 * H0))
        k, m = round(W0 * sc / 14), round(H0 * sc / 14)
        while (k * 14) * (m * 14) > pixel_limit:
            if k / m > W0 / H0: k -= 1
            else: m -= 1
        W, H = max(1, k) * 14, max(1, m) * 14
        arr = np.stack([np.asarray(im.resize((W, H), Image.Resampling.LANCZOS)) for im in ims])
        return torch.from_numpy(arr).permute(0, 3, 1, 2).float().div(255)

    def _run_pi3x(self, paths):
        import torch
        imgs = self._pi3_load(paths).to("cuda")
        t0 = ls._gpu_timer_start()
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=dtype):
            res = self.model(imgs[None])
        secs, peak = ls._gpu_timer_stop(t0)
        f = lambda x: x.detach().float().cpu().numpy()[0]
        c2w = f(res["camera_poses"])
        w2c = np.linalg.inv(c2w)[:, :3, :4]
        pts, loc = f(res["points"]), f(res["local_points"])
        conf = 1 / (1 + np.exp(-f(res["conf"])[..., 0]))
        im = (imgs.permute(0, 2, 3, 1).cpu().numpy() * 255).astype(np.uint8)
        n, h, w = loc.shape[:3]
        K = np.repeat(np.array([[[w, 0, w / 2], [0, w, h / 2], [0, 0, 1.0]]]), n, 0)   # not used (points given)
        return ls.Recon(im, loc[..., 2], conf, w2c, K, seconds=secs, peak_gb=peak, points=pts,
                        extra={"model_metric": float(f(res["metric"]).ravel()[0]) if "metric" in res else np.nan})

    def _run_mapanything(self, paths):
        from mapanything.utils.image import load_images
        views = load_images(list(paths))
        t0 = ls._gpu_timer_start()
        preds = self.model.infer(views, memory_efficient_inference=True, use_amp=True, amp_dtype="bf16",
                                 apply_mask=True, mask_edges=True)
        secs, peak = ls._gpu_timer_stop(t0)
        g = lambda x: x.detach().float().cpu().numpy()[0]
        pts = np.stack([g(p["pts3d"]) for p in preds])
        depth = np.stack([g(p["depth_z"])[..., 0] for p in preds])
        conf = np.stack([g(p["conf"]) for p in preds])
        c2w = np.stack([g(p["camera_poses"]) for p in preds])
        K = np.stack([g(p["intrinsics"]) for p in preds])
        im = np.stack([g(p["img_no_norm"]) for p in preds])
        im = (np.clip(im * (255 if im.max() <= 1.5 else 1), 0, 255)).astype(np.uint8)
        return ls.Recon(im, depth, conf, np.linalg.inv(c2w)[:, :3, :4], K, seconds=secs, peak_gb=peak, points=pts)

    def unload(self):
        self.model = None
        gc.collect()
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:
            pass


def load(name: str) -> Runner:
    return Runner(name)


def gpu_name():
    try:
        import torch
        return torch.cuda.get_device_name(0)
    except Exception:
        return "cpu"
