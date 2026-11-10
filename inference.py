"""Single-scene inference with a trained p3vlm (tune3d) checkpoint.

Builds the model from a training config, loads a checkpoint, loads one ScanNet
3DGS scene exactly like the training datasets do, and generates an answer.

Examples (run from the repository root, on a GPU node):

  # scene-level question answering (ScanQA-style prompt)
  python inference.py --ckpt training_results/p3vlm_tune3d_stage2_posttrain/best.pth \
      --scene scene0011_00 --task qa --question "What color is the chair in the kitchen?"

  # describe the object at a 3D point (world coordinates, metres)
  python inference.py --ckpt <ckpt> --scene scene0011_00 --task describe --point 1.2 3.4 0.8

  # classify the object at a 3D point / caption the whole scene / free-form prompt
  python inference.py --ckpt <ckpt> --scene scene0011_00 --task classify --point 1.2 3.4 0.8
  python inference.py --ckpt <ckpt> --scene scene0011_00 --task scene_caption
  python inference.py --ckpt <ckpt> --scene scene0011_00 --task custom --prompt "How many chairs are there?"

The prompt templates are the ones used in training (data/datasets_gsplan_1000.py),
so answers are in the trained format, e.g. "<class>, <caption>" for --task describe.
"""
import os as _os, sys as _sys
# the vendored SceneSplat code imports `pointcept` as a top-level package
_ROOT = _os.path.dirname(_os.path.abspath(__file__))
for _p in (_ROOT, _os.path.join(_ROOT, "model", "scenesplat_orig")):
    if _p not in _sys.path:
        _sys.path.insert(0, _p)

import argparse
import os

import numpy as np
import torch
from accelerate import PartialState
from omegaconf import OmegaConf

# training prompt templates: task -> (instruction, ds tag, needs a 3D point)
TASKS = {
    "qa": ("Answer the question: {question}", "ScanQA", False),
    "describe": ("Classify and describe in detail the object located at the given 3D point "
                 "<|box_start|>({p0},{p1},{p2}),<|box_end|>.", "Scan2Cap", True),
    "classify": ("Classify the object located at the given 3D point "
                 "<|box_start|>({p0},{p1},{p2}),<|box_end|>.", "GSClassificationScanNet", True),
    "scene_caption": ("Describe the scene.", "SceneCap3DLLM", False),
    "custom": ("{prompt}", "ScanQA", False),
}
NO_LOC = np.array([-100, -100, -100])


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="configs/tune3d/stage2_posttrain.yaml",
                   help="training config the checkpoint was trained with")
    p.add_argument("--ckpt", required=True,
                   help="checkpoint dir (e.g. <exp_dir>/best.pth) or a pytorch_model.bin file")
    p.add_argument("--scene", required=True, help="ScanNet scene id, e.g. scene0011_00")
    p.add_argument("--scannet-root", default=None,
                   help="ScanNet 3DGS root (default: paths.scannet_gs from the config / $SCANNET_GS_ROOT)")
    p.add_argument("--task", choices=sorted(TASKS), default="qa")
    p.add_argument("--question", default=None, help="question for --task qa")
    p.add_argument("--prompt", default=None, help="raw instruction for --task custom")
    p.add_argument("--point", type=float, nargs=3, default=None, metavar=("X", "Y", "Z"),
                   help="3D point in world coordinates (metres) for describe/classify; "
                        "optional for custom (adds the point as a location token)")
    p.add_argument("--seed", type=int, default=0, help="seed for the scene subsampling")
    return p.parse_args()


def load_scene(cfg, scene_id, root):
    """Load + subsample a scene with the same code path as the training datasets."""
    from data.datasets_gsplan_1000 import GSBase

    class _Scene(GSBase):
        def __init__(self, cfg, root):
            super().__init__(cfg)
            self.split = "val"          # val-style split search order + deterministic prompt points
            self.scannet_base = root

    return _Scene(cfg, root).load_gs_scene(scene_id, root)


def to_scene_frame(point, scan):
    """World metres -> the [0, 1000] normalised scene frame used for point prompts."""
    mn = np.asarray(scan["min_range"], dtype=np.float64)
    rng = np.maximum(np.asarray(scan["max_range"], dtype=np.float64) - mn, 1e-6)
    return np.clip((np.asarray(point, dtype=np.float64) - mn) / rng * 1000.0, 0, 1000).astype(np.int64)


def build_batch(cfg, args, scan):
    from data.data_utils import pad_tensors
    from common.misc import default_collate

    template, ds, needs_point = TASKS[args.task]
    if needs_point and args.point is None:
        raise SystemExit(f"--task {args.task} needs --point X Y Z")
    if args.task == "qa" and not args.question:
        raise SystemExit("--task qa needs --question")
    if args.task == "custom" and not args.prompt:
        raise SystemExit("--task custom needs --prompt")

    loc = to_scene_frame(args.point, scan) if args.point is not None else NO_LOC
    instruction = template.format(question=args.question, prompt=args.prompt,
                                  p0=loc[0], p1=loc[1], p2=loc[2])
    if args.task == "custom" and args.point is not None:
        instruction += f" <|box_start|>({loc[0]},{loc[1]},{loc[2]}),<|box_end|>"

    max_len = cfg.dataset_wrapper_args.max_obj_len
    item = {
        "prompt": instruction,                    # get_prompts(json_structure=False) == instruction
        "source": "scannet",
        "scene_id": args.scene,
        "ds": ds,
        # same padding as data/dataset_wrapper.py::GSObjPadDatasetWrapper
        "feat": pad_tensors(scan["feat"], lens=max_len, pad=100.0).float(),
        "coord": pad_tensors(scan["coord"], lens=max_len, pad=100.0).float(),
        "grid_size": pad_tensors(scan["grid_size"], lens=max_len, pad=1.0).float(),
        "obj_locs": loc,
        "anchor_locs": loc,
        "min_range": scan["min_range"],
        "max_range": scan["max_range"],
    }
    return default_collate([item]), instruction


def to_device(x, device):
    if torch.is_tensor(x):
        return x.to(device)
    if isinstance(x, dict):
        return {k: to_device(v, device) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(to_device(v, device) for v in x)
    return x


def main():
    args = parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("inference needs a CUDA GPU (the SceneSplat backbone and the LLM run on cuda)")
    PartialState()                       # accelerate logging used by the model/data code
    torch.manual_seed(args.seed)

    cfg = OmegaConf.load(args.config)
    OmegaConf.resolve(cfg)
    cfg.mode = "test"
    root = args.scannet_root or cfg.paths.scannet_gs

    scan = load_scene(cfg, args.scene, root)
    batch, instruction = build_batch(cfg, args, scan)

    from model.gsvlm_agent import GSAgent
    model = GSAgent(cfg)
    ckpt = os.path.join(args.ckpt, "pytorch_model.bin") if os.path.isdir(args.ckpt) else args.ckpt
    state = torch.load(ckpt, map_location="cpu")
    # checkpoints hold only the trained params (bridge, LoRA, tuned 3D encoder);
    # frozen weights come from Qwen3-VL / SceneSplat, hence strict=False like the trainer
    result = model.load_state_dict(state, strict=False)
    if result.unexpected_keys:
        print(f"WARNING: {len(result.unexpected_keys)} checkpoint keys did not match the model, "
              f"e.g. {result.unexpected_keys[:3]} -- is --config the config this checkpoint was trained with?")
    print(f"loaded {len(state)} tensors from {ckpt}")

    model.to("cuda").eval()
    with torch.no_grad():
        out = model.generate(to_device(batch, "cuda"))

    print(f"\n[{args.scene}] {instruction}\n>>> {out['output_txt'][0].strip()}")


if __name__ == "__main__":
    main()
