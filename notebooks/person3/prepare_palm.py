#!/usr/bin/env python
"""

PALM ships one zip per subject for images/cameras/masks (zips/<id>.zip) and one
per subject for the 3dMD scans (meshes/<id>.zip). Use XR20B for images (27 GB
total, smaller images - fine for a T4) and the meshes zips for ground truth.

A) You already downloaded zips (e.g. to Google Drive or Pelle project storage):
   python prepare_palm.py --zips-dir /path/PALM/XR20B/zips \
       --meshes-dir /path/PALM/XR20A/meshes --n 20 --out /path/palm_subset

B) Download straight from Hugging Face (after your access request is approved):
   python prepare_palm.py --hf-repo shampali/PALM-Dataset --n 20 --out /path/palm_subset
   (lists the repo and picks files whose path ends in zips/<id>.zip / meshes/<id>.zip;
    prefers XR20B for images.)

Result:  <out>/subjects/<id>/{cameras.npy, images/, masks/, ...}
         <out>/meshes/<id>/...scan files...
"""
import argparse
import glob
import os
import re
import shutil
import zipfile


def unzip_flat(zpath, dest):
    """Unzip; if everything sits in one top folder, move its content up."""
    if os.path.isdir(dest) and os.listdir(dest):
        return dest
    tmp = dest + "_tmp"
    with zipfile.ZipFile(zpath) as z:
        z.extractall(tmp)
    entries = [e for e in os.listdir(tmp) if not e.startswith("__MACOSX")]
    src = os.path.join(tmp, entries[0]) if len(entries) == 1 and os.path.isdir(os.path.join(tmp, entries[0])) else tmp
    # cameras.npy may be one level deeper still
    hit = glob.glob(os.path.join(src, "**", "cameras.npy"), recursive=True)
    if hit:
        src = os.path.dirname(hit[0])
    shutil.move(src, dest)
    shutil.rmtree(tmp, ignore_errors=True)
    return dest


def pick_ids(available, n, ids=None):
    if ids:
        return [i for i in ids if i in available]
    av = sorted(available)
    step = max(1, len(av) // n)           # spread over the id range (more variety)
    return av[::step][:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zips-dir"); ap.add_argument("--meshes-dir")
    ap.add_argument("--hf-repo"); ap.add_argument("--hf-cache", default=None)
    ap.add_argument("--n", type=int, default=20); ap.add_argument("--ids", nargs="*")
    ap.add_argument("--out", required=True)
    ap.add_argument("--delete-zips", action="store_true", help="free disk after unzipping (Colab)")
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, "subjects"), exist_ok=True)
    os.makedirs(os.path.join(a.out, "meshes"), exist_ok=True)
    idre = re.compile(r"(\d{4})\.zip$")

    if a.hf_repo:
        from huggingface_hub import list_repo_files, hf_hub_download
        tok = os.environ.get("HF_TOKEN")
        files = list_repo_files(a.hf_repo, repo_type="dataset", token=tok)
        img = {}
        for f in files:
            m = idre.search(f)
            if m and "/zips/" in "/" + f and "mesh" not in f.lower():
                if m.group(1) not in img or "XR20B" in f:
                    img[m.group(1)] = f
        msh = {idre.search(f).group(1): f for f in files if idre.search(f) and "meshes/" in f}
        ids = pick_ids(set(img) & set(msh) if msh else set(img), a.n, a.ids)
        print(f"{len(img)} image zips, {len(msh)} mesh zips in repo; using {ids}")
        for i in ids:
            for kind, table in (("subjects", img), ("meshes", msh)):
                if i not in table:
                    continue
                zp = hf_hub_download(a.hf_repo, table[i], repo_type="dataset", token=tok, cache_dir=a.hf_cache)
                unzip_flat(zp, os.path.join(a.out, kind, i))
                if a.delete_zips:
                    os.remove(os.path.realpath(zp))
                print("  ok", kind, i)
    else:
        img = {idre.search(p).group(1): p for p in glob.glob(os.path.join(a.zips_dir, "*.zip")) if idre.search(p)}
        msh = {idre.search(p).group(1): p for p in glob.glob(os.path.join(a.meshes_dir or "", "*.zip")) if idre.search(p)}
        ids = pick_ids(set(img) & set(msh) if msh else set(img), a.n, a.ids)
        print(f"using {ids}")
        for i in ids:
            unzip_flat(img[i], os.path.join(a.out, "subjects", i))
            if i in msh:
                unzip_flat(msh[i], os.path.join(a.out, "meshes", i))
            print("  ok", i)
    print("Next: python run_person3.py inspect-palm --palm-root", os.path.join(a.out, "subjects"),
          "--mesh-root", os.path.join(a.out, "meshes"))


if __name__ == "__main__":
    main()
