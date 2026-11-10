import copy as cp
import math
import os
from datetime import datetime

import torch.optim as optim
import wandb
from fvcore.common.registry import Registry
from torch.optim.lr_scheduler import LambdaLR

from common.type_utils import cfg2dict

TRAINER_REGISTRY = Registry('Trainer')


class Tracker():
    def __init__(self, cfg):
        self.reset(cfg)

    def step(self):
        self.epoch += 1
        self.loader_step = 0

    def step_loader(self):
        self.loader_step += 1

    def reset(self, cfg):
        self.exp_name = f"{cfg.note}-{datetime.now().strftime('%Y-%m-%d-%H:%M:%S')}"
        self.run_id = wandb.util.generate_id()
        self.epoch = 0
        self.loader_step = 0
        self.overall_best_result = 0

    def state_dict(self):
        return {
            'run_id': self.run_id, 'epoch': self.epoch, 'exp_name': self.exp_name,
            'loader_step': self.loader_step, 'overall_best_result': self.overall_best_result,
        }

    def load_state_dict(self, state_dict):
        state_dict = cp.deepcopy(state_dict)
        self.run_id = state_dict['run_id']
        self.epoch = state_dict['epoch']
        self.loader_step = state_dict['loader_step']
        self.exp_name = state_dict['exp_name']
        self.overall_best_result = state_dict['overall_best_result']


def linear_warmup_cosine_decay(step, warmup_step, total_step):
    if step <= warmup_step:
        return 1e-3 + step / warmup_step * (1 - 1e-3)
    return max(0.5 * (1 + math.cos((step - warmup_step) / (total_step - warmup_step) * math.pi)), 1e-5)


def build_param_groups(cfg, named_params):
    """Split learnable params into per-LR optimizer groups.

    OPT-IN: with no `training.optim.param_groups` in the config this returns the
    plain list of tensors, i.e. byte-for-byte the previous single-LR behaviour.
    Keep it that way — each training stage is a separate `python launch.py`, so an
    in-flight job re-imports this module between stages and must not change recipe
    mid-run.

    Why groups: ~95% of the learnable params are the randomly-initialised bridge
    (visual_projector, scene_context_extractor, prompt_feature_refiner,
    location_token_extractor, voxel3DPositionalEncoding); only ~11.8M are LoRA
    adapters on pretrained attention weights. Fresh modules tolerate a much larger
    LR than LoRA does, and a single global LR has to compromise between them.

    Config:
        training.optim.args.lr: 5.0e-4        # fallback -> the bridge
        training.optim.param_groups:
          - name: lora
            match: ["lora_"]                  # substring match on parameter name
            lr: 1.5e-4
            weight_decay: 0.0                 # optional, else optim.args value

    First matching group wins; anything unmatched lands in the fallback group at
    optim.args.lr. LambdaLR scales every group by the SAME warmup/cosine shape
    while each keeps its own base lr, so the schedule stays consistent and
    train/lr/group_{i} is logged per group (leo_trainer.py:352).
    """
    optim_cfg = cfg.training.optim
    spec = optim_cfg.get('param_groups', None) if hasattr(optim_cfg, 'get') else None
    if not spec:
        return list(named_params.values())

    buckets = [[] for _ in spec]
    fallback, assigned = [], {}
    for name, p in named_params.items():
        for gi, g in enumerate(spec):
            if any(m in name for m in g.match):
                buckets[gi].append(p)
                assigned[gi] = assigned.get(gi, 0) + p.numel()
                break
        else:
            fallback.append(p)

    groups = []
    for gi, (g, params) in enumerate(zip(spec, buckets)):
        if not params:
            raise ValueError(
                f"param_groups[{gi}] (name={g.get('name', gi)}, match={list(g.match)}) "
                f"matched NO parameters. That silently drops the intended LR, so it is "
                f"fatal rather than a warning. Check the names in the model's "
                f"'Tuned parameters' log line."
            )
        entry = {'params': params, 'lr': float(g.lr)}
        if 'weight_decay' in g:
            entry['weight_decay'] = float(g.weight_decay)
        groups.append(entry)
        print(f"[param_groups] {g.get('name', gi):10s} lr={float(g.lr):<9.2e} "
              f"{len(params):4d} tensors, {assigned.get(gi, 0)/1e6:.1f}M params", flush=True)
    if fallback:
        groups.append({'params': fallback, 'lr': float(optim_cfg.args.lr)})
        n = sum(p.numel() for p in fallback)
        print(f"[param_groups] {'(default)':10s} lr={float(optim_cfg.args.lr):<9.2e} "
              f"{len(fallback):4d} tensors, {n/1e6:.1f}M params", flush=True)
    return groups


def get_scheduler(cfg, optimizer, total_steps):
    lambda_func = lambda step: globals()[cfg.training.schedule.name](step, cfg.training.schedule.args.warmup_steps, total_steps)
    return LambdaLR(optimizer=optimizer, lr_lambda=lambda_func)


def build_optim(cfg, params, total_steps):
    optimizer = getattr(optim, cfg.training.optim.name)(params, **cfg2dict(cfg.training.optim.args))
    scheduler = get_scheduler(cfg, optimizer, total_steps)
    return optimizer, scheduler


def latest_checkpoint(path):
    if not os.path.exists(path):
        return ""
    checkpoints = [os.path.join(path, f) for f in os.listdir(path)]
    if len(checkpoints) == 0:
        return ""
    return max(checkpoints, key=os.path.getmtime)


def build_trainer(cfg):
    return TRAINER_REGISTRY.get(cfg.trainer)(cfg)
