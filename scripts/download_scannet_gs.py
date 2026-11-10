"""Download the ScanNet 3DGS scenes used by p3vlm.

Source: the gated Hugging Face dataset
    GaussianWorld/scannet_default_fixed_xyz_3dgs_preprocessed_wo_feat
(accept its terms on the dataset page, then `huggingface-cli login` or export HF_TOKEN).
It stores one zip per scene (<split>/<scene_id>.zip). This script extracts only the
assets the data loader reads into

    <root>/<split>/<scene_id>/{coord,color,quat,scale,opacity,instance}.npy

`instance.npy` is needed for the surface point prompts (data.prompt_point=surface).
Re-running skips scenes that are already complete, so an interrupted download resumes.

    python scripts/download_scannet_gs.py --root data_root/scannet_gs --splits train,val
"""
import argparse
import os
import tempfile
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed

from huggingface_hub import HfApi, hf_hub_download

REPO = "GaussianWorld/scannet_default_fixed_xyz_3dgs_preprocessed_wo_feat"
ASSETS = ("coord", "color", "quat", "scale", "opacity", "instance")


def scene_complete(dest):
    return all(os.path.isfile(os.path.join(dest, f"{a}.npy")) for a in ASSETS)


def fetch_scene(repo, split, scene, root, token):
    dest = os.path.join(root, split, scene)
    if scene_complete(dest):
        return scene, "skip"
    os.makedirs(dest, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        zpath = hf_hub_download(repo, f"{split}/{scene}.zip", repo_type="dataset",
                                token=token, local_dir=tmp)
        with zipfile.ZipFile(zpath) as z:
            names = set(z.namelist())
            for a in ASSETS:
                member = f"{split}/{scene}/{a}.npy"      # never trust member paths: only exact names
                if member not in names:
                    raise RuntimeError(f"{scene}: {member} missing from archive")
                out = os.path.join(dest, f"{a}.npy")
                with z.open(member) as src, open(out + ".part", "wb") as dst:
                    while chunk := src.read(1 << 20):
                        dst.write(chunk)
                os.replace(out + ".part", out)
    return scene, "ok"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=os.environ.get("SCANNET_GS_ROOT", "data_root/scannet_gs"))
    ap.add_argument("--splits", default="train,val")
    ap.add_argument("--repo", default=REPO)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--dry-run", action="store_true", help="only list what would be downloaded")
    args = ap.parse_args()

    token = os.environ.get("HF_TOKEN")              # falls back to the cached `huggingface-cli login`
    files = HfApi().list_repo_files(args.repo, repo_type="dataset", token=token)
    os.makedirs(args.root, exist_ok=True)
    for split in [s.strip() for s in args.splits.split(",") if s.strip()]:
        scenes = sorted(f[len(split) + 1:-4] for f in files
                        if f.startswith(f"{split}/") and f.endswith(".zip") and f.count("/") == 1)
        todo = [s for s in scenes if not scene_complete(os.path.join(args.root, split, s))]
        print(f"[{split}] {len(scenes)} scenes, {len(todo)} to download -> {args.root}/{split}")
        if args.dry_run or not todo:
            continue
        failed = []
        with ThreadPoolExecutor(args.workers) as pool:
            futs = {pool.submit(fetch_scene, args.repo, split, s, args.root, token): s for s in todo}
            for i, fut in enumerate(as_completed(futs), 1):
                try:
                    fut.result()
                except Exception as e:  # noqa: BLE001 - report and keep going, re-run to retry
                    failed.append(futs[fut])
                    print(f"  FAIL {futs[fut]}: {e}")
                if i % 50 == 0 or i == len(todo):
                    print(f"  {i}/{len(todo)} done")
        if failed:
            raise SystemExit(f"[{split}] {len(failed)} scenes failed; re-run to retry: {failed[:5]}...")


if __name__ == "__main__":
    main()
