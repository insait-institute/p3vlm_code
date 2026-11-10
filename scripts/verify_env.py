"""
Verify the p3vlm environment.

Run on a GPU node for the full check (CUDA extensions execute on-device):
    micromamba run -n p3vlm python scripts/verify_env.py

Without a GPU it still runs the import checks and reports cuda_avail=False.
"""
import importlib
import warnings

warnings.filterwarnings("ignore")

IMPORTS = [
    "torch", "torchvision", "torchaudio",
    "flash_attn", "pointops", "pointgroup_ops", "spconv",
    "torch_geometric", "torch_scatter", "torch_cluster",
    "transformers", "sentence_transformers", "peft", "timm",
    "datasets", "evaluate", "open3d", "trimesh",
    "numpy", "quaternion", "transforms3d", "fvcore", "hydra", "submitit", "wandb",
]
OPTIONAL = set()

import torch  # noqa: E402

print(f"torch {torch.__version__} | built for CUDA {torch.version.cuda} | "
      f"cuda_avail={torch.cuda.is_available()}")
print(f"transformers {importlib.import_module('transformers').__version__}")
print("-" * 50)

failures = []
for mod in IMPORTS:
    try:
        importlib.import_module(mod)
        print(f"OK   {mod}")
    except Exception as e:  # noqa: BLE001
        tag = "WARN" if mod in OPTIONAL else "FAIL"
        print(f"{tag} {mod} -> {repr(e).splitlines()[0][:120]}")
        if mod not in OPTIONAL:
            failures.append(mod)

print("-" * 50)

if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    try:
        from flash_attn import flash_attn_func
        q = torch.randn(2, 128, 8, 64, device="cuda", dtype=torch.float16)
        o = flash_attn_func(q, q, q)
        torch.cuda.synchronize()
        print(f"flash_attn on-device OK  {tuple(o.shape)} {o.dtype}")

        import pointops
        xyz = torch.rand(1024, 3, device="cuda")
        off = torch.tensor([1024], device="cuda", dtype=torch.int32)
        idx = pointops.farthest_point_sampling(
            xyz, off, torch.tensor([128], device="cuda", dtype=torch.int32))
        torch.cuda.synchronize()
        print(f"pointops fps on-device OK  {tuple(idx.shape)}")
    except Exception as e:  # noqa: BLE001
        print(f"FAIL on-device test -> {repr(e).splitlines()[0][:160]}")
        failures.append("gpu-smoke")
else:
    print("NOTE: no GPU visible — import-only check. Re-run on a GPU node for "
          "the on-device test.")

print("=" * 50)
if failures:
    print(f"RESULT: FAILED -> {failures}")
    raise SystemExit(1)
print("RESULT: ALL REQUIRED CHECKS PASSED")
