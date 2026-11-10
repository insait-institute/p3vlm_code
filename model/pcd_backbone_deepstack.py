import os

import torch
from accelerate.logging import get_logger
from einops import rearrange
from hydra.utils import instantiate
from torch import nn

# from model.pointnetpp.pointnetpp import PointNetPP
# from model.pointnext.pointnext import PointNext
# from model.pointbert.pointbert import PointBERT
from model.utils import disabled_train

# from model.scenesplat.pointcept.models import build_model as build_model_pointcept

# import os
# from model.scenesplat.pointcept.utils.config import Config, DictAction
# from model.scenesplat.pointcept.engines.defaults import create_ddp_model
from model.scenesplat_orig.model_build import create_pointcept as create_pointcept_scenesplat

logger = get_logger(__name__)

def param_checksum(model):
    return sum(p.sum().item() for p in model.parameters())


import torch
import torch.nn as nn

class Projector(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim=None):
        super().__init__()
        if hidden_dim is None:
            hidden_dim = output_dim
        self.input_norm = nn.LayerNorm(input_dim)
        self.mlp_head = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),  # index 0
            nn.GELU(),                          # index 1
            nn.Linear(hidden_dim, output_dim),  # index 2
        )

    def forward(self, x):
        x = self.input_norm(x)
        return self.mlp_head(x)


class Projectors(nn.Module):
    def __init__(self, lang_input_dim, lang_output_dim,
                 dino_input_dim, dino_output_dim,
                 lang_hidden_dim=None, dino_hidden_dim=None,
                 use_dino=True):
        super().__init__()
        self.use_dino=use_dino
        if not use_dino:
            self.lang = Projector(lang_input_dim, lang_output_dim, lang_hidden_dim)
        else:
            self.dino = Projector(dino_input_dim, dino_output_dim, dino_hidden_dim)

    def forward(self, features):#, dino_features):
        out = self.dino(features) if self.use_dino else self.lang(features)
        return out


def build_projectors_from_state_dict(state_dict, prefix="projectors.", use_dino=True):
    """
    Infer dimensions from the state dict and instantiate + load the projectors.
    Expects keys like:
        projectors.lang.input_norm.weight         -> (input_dim,)
        projectors.lang.mlp_head.0.weight         -> (hidden_dim, input_dim)
        projectors.lang.mlp_head.2.weight         -> (output_dim, hidden_dim)
        (same pattern for dino)
    """
    def infer_dims(name):
        # input_dim from input_norm
        input_dim  = state_dict[f"{prefix}{name}.input_norm.weight"].shape[0]
        # hidden_dim from first linear
        hidden_dim = state_dict[f"{prefix}{name}.mlp_head.0.weight"].shape[0]
        # output_dim from second linear
        output_dim = state_dict[f"{prefix}{name}.mlp_head.2.weight"].shape[0]
        return input_dim, hidden_dim, output_dim

    lang_input, lang_hidden, lang_output = infer_dims("lang")
    dino_input, dino_hidden, dino_output = infer_dims("dino")

    projectors = Projectors(
        lang_input_dim=lang_input,   lang_output_dim=lang_output,   lang_hidden_dim=lang_hidden,
        dino_input_dim=dino_input,   dino_output_dim=dino_output,   dino_hidden_dim=dino_hidden,
        use_dino=use_dino,
    )

    # Strip top-level prefix so keys align with the module's own state dict
    model_kwd = "dino" if use_dino else "lang"
    local_state = {
        k[len(prefix):]: v
        for k, v in state_dict.items()
        if k.startswith(prefix) and model_kwd in k  # ignore dino weights if present
    }
    projectors.load_state_dict(local_state, strict=True)
    #projectors.eval()
    return projectors


def build_enc0_to_enc4_map(pcd_logs):
    """
    Returns a (N0,) tensor where entry i = the enc4 voxel index
    that enc0 point i ultimately belongs to.
    """
    _, batchid1, _, inv1 = pcd_logs['enc1']
    _, batchid2, _, inv2 = pcd_logs['enc2']
    _, batchid3, _, inv3 = pcd_logs['enc3']
    feat4, batchid4, _, inv4 = pcd_logs['enc4']

    # inv1: (N0,) → enc1 index
    # inv2: (N1,) → enc2 index
    # chain: enc0 → enc1 → enc2 → enc3 → enc4
    enc0_to_enc1 = inv1                          # (N0,)
    enc0_to_enc2 = inv2[enc0_to_enc1]            # (N0,)
    enc0_to_enc3 = inv3[enc0_to_enc2]            # (N0,)
    enc0_to_enc4 = inv4[enc0_to_enc3]            # (N0,)

    return enc0_to_enc4

def invert_pooling(pooling_inverse, num_current):
        """
        pooling_inverse: (N_prev,) mapping prev -> current
        returns: (num_current,) mapping current -> one prev index
        """
        device = pooling_inverse.device
        N_prev = pooling_inverse.shape[0]

        # We pick the *first* occurrence using scatter_reduce (amin)
        prev_indices = torch.arange(N_prev, device=device)

        out = torch.full((num_current,), N_prev, device=device)

        out = torch.scatter_reduce(
            out,
            0,
            pooling_inverse,
            prev_indices,
            reduce="amin",
            include_self=False
        )

        return out
# ─────────────────────────────────────────────────────────────────────────────
    
# How many non-GT voxels to sample per level as negatives.
# Kept small intentionally — you want hard negatives (nearby voxels),
# not random distant ones that are trivially different.
_N_OTHER = 8    
class PointcloudBackboneDeepstack(nn.Module):
    def __init__(self, cfg, dino=512):
        super().__init__()
        checkpoint = torch.load(cfg.path)
        state_dict = checkpoint['state_dict'] if 'state_dict' in checkpoint else checkpoint
                
        if cfg.flavor == "Chorus":
            raise NotImplementedError(
                "vision3d.backbone.flavor=Chorus is not part of this release; "
                "use flavor=SceneSplat (the PT-v3 SceneSplat backbone)."
            )
        else:
            self.chorus=False
            self.pcd_net = create_pointcept_scenesplat(cfg)
            new_state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
        checksum_before = param_checksum(self.pcd_net)
        
        result =self.pcd_net.load_state_dict(new_state_dict, strict=False)
        
        '''
        if is_ddp_model and not state_dict_has_module:
            # Add 'module.' prefix
            new_state_dict = {'module.' + k: v for k, v in state_dict.items()}
            result =self.pcd_net.load_state_dict(new_state_dict, strict=False)
        elif not is_ddp_model and state_dict_has_module:
            # Remove 'module.' prefix
            new_state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
            result =self.pcd_net.load_state_dict(new_state_dict, strict=False)
        else:
            # No adjustment needed
            result = self.pcd_net.load_state_dict(state_dict, strict=False)
        '''
        checksum_after = param_checksum(self.pcd_net)
        logger.info(f"Load weights from {cfg.path} with checksum before: {checksum_before}, after: {checksum_after}, load result: {result}")
        self.backbone_name = cfg.net._target_.split('.')[-1]
        backbone_module = None
        if hasattr(self.pcd_net, "module"):
            backbone_module = getattr(self.pcd_net.module, "backbone", None)
        else:
            backbone_module = getattr(self.pcd_net, "backbone", None)

        if backbone_module is not None:
            enc_channels = getattr(backbone_module, "enc_channels", None)
            self.out_dim = getattr(backbone_module, "out_dim", enc_channels[-1] if enc_channels else 768)
        else:
            self.out_dim = 768
        logger.info(f"Build PointcloudBackbone: {self.backbone_name}")


        self.freeze = cfg.freeze
        

        model_ref = self.pcd_net.module if hasattr(self.pcd_net, "module") else self.pcd_net
        self.expected_feat_dim = None
        backbone = getattr(model_ref, "backbone", None)
        if backbone is not None and hasattr(backbone, "embedding"):
            stem = getattr(backbone.embedding, "stem", None)
            if stem is not None:
                linear_layer = getattr(stem, "linear", None)
                conv_layer = getattr(stem, "conv", None)
                if linear_layer is not None:
                    self.expected_feat_dim = linear_layer.weight.shape[1]
                elif conv_layer is not None:
                    self.expected_feat_dim = conv_layer.in_channels
                    
        # In __init__, after the load_state_dict block:
        self.hidden_states = {}

        # ____________________ HOOKS __________________
        def make_hook(name):
            def hook(module, input, output):
                
                if hasattr(output, 'feat'):
                    self.hidden_states[name] = (output.feat, output.batch, output.coord, 
                                                output.pooling_inverse if hasattr(output, 'pooling_inverse') else None)
                else:
                    self.hidden_states[name] = (output, None)
            return hook
        
        if self.chorus:
            for name in ['enc4']:
                stage = getattr(self.pcd_net.enc, name, None)
                if stage is not None:
                    stage.register_forward_hook(make_hook(name))
                    logger.info(f"Registered hook on enc.{name}")
                else:
                    logger.warning(f"Stage {name} not found on encoder")
        else:
            def make_hook_ss(name):
                def hook(module, args, result):
                    self.hidden_states[name] = (
                        dict.__getitem__(result, 'feat'),
                        dict.__getitem__(result, 'batch'),
                        dict.__getitem__(result, 'coord'),
                    )
                return hook
            for name in ['enc3']:
                stage = getattr(self.pcd_net.backbone.enc, name, None)
                if stage is not None:
                    stage.register_forward_hook(make_hook_ss(name))
                    logger.info(f"Registered hook on enc.{name}")
                else:
                    logger.warning(f"Stage {name} not found on encoder")
                    
            # _____________ REMOVE DECODER ________________
            # backbone.drop_decoder: replace the PT-v3 decoder with Identity.
            #
            # Why this is safe for captioning: forward_scenesplat() discards the
            # backbone's return value (`_ = self.pcd_net(...)`) and reads features
            # only from self.hidden_states['enc3'], captured by the forward hook
            # registered on the ENCODER above, so the decoder's output never
            # reaches the model. The decoder is 74.15M of the backbone's 91.73M
            # params (80.8%); dropping it frees that memory.
            #
            # No checkpoint impact: the trainer saves only learnable params and the
            # decoder is never trainable, so no 'scene_transformer'/'.dec.' keys
            # exist in any checkpoint. Toggling this flag cannot break loading.
            self.drop_decoder = bool(getattr(cfg, 'drop_decoder', False))
            if self.drop_decoder:
                _bb = getattr(self.pcd_net, 'backbone', None)
                if _bb is not None and hasattr(_bb, 'dec') and not isinstance(_bb.dec, nn.Identity):
                    _n = sum(p.numel() for p in _bb.dec.parameters())
                    _bb.dec = nn.Identity()
                    logger.info(f"[drop_decoder] PT-v3 decoder replaced with Identity "
                                f"({_n/1e6:.2f}M params freed; its output was discarded)")
                else:
                    logger.warning("[drop_decoder] requested but no backbone.dec found")


        if dino in [1024, 1152]:
            # --- Projectors ---
            proj_state_dict = {k: v for k, v in new_state_dict.items() if k.startswith("projectors.")}
            self.projectors = build_projectors_from_state_dict(proj_state_dict, use_dino=dino==1024)
        else:
            self.projectors = None
            
        self.out_dim_pcdModule = dino

        if self.freeze:
            for p in self.parameters():
                p.requires_grad = False
            self.eval()
            self.train = disabled_train
            logger.info(f"Freeze {self.backbone_name}")

        # backbone.tune_encoder — unfreeze ONLY the PT-v3 encoder (+ embedding),
        # leaving the decoder and the outer segmentor frozen. Applied AFTER the
        # freeze block so it overrides it.
        #
        # Three things are required and none of them is just requires_grad:
        #   1. forward() must not run under @torch.no_grad() -> see forward().
        #   2. spconv records the indice pairs needed for BACKWARD only for convs
        #      that ran in train mode, so those modules get .training = True while
        #      the module tree stays in eval (deterministic BN/dropout/drop-path).
        #      (Without this, backward asserts `!indices.empty()`.)
        #   3. self.train must not be disabled_train, or accelerate/DDP cannot put
        #      the module back into a consistent mode.
        #
        # COST: gradients through the encoder mean its activations for ~90k
        # gaussians/scene are kept for backward. Stage 2 already OOMs at batch 16
        # on a 140GB H200 without this, so lower BATCHSIZE (and raise GRAD_ACCUM)
        # when enabling it.
        self.tune_encoder = bool(getattr(cfg, 'tune_encoder', False))
        if self.tune_encoder:
            _bb = getattr(self.pcd_net, "backbone", self.pcd_net)
            for p in self.parameters():
                p.requires_grad = False
            _n, _t = 0, 0
            for _mod_name in ('embedding', 'enc'):
                _m = getattr(_bb, _mod_name, None)
                if _m is None:
                    logger.warning(f"[tune_encoder] backbone has no '{_mod_name}'")
                    continue
                for p in _m.parameters():
                    p.requires_grad = True
                    _n += p.numel(); _t += 1
            if _n == 0:
                raise RuntimeError(
                    "[tune_encoder] requested but no encoder parameters were found to "
                    "unfreeze — refusing to run a config that silently trains nothing."
                )
            # spconv needs train-mode convs to keep backward pairs (see 2 above)
            nn.Module.train(self, False)
            _n_spconv = 0
            for m in _bb.modules():
                if type(m).__module__.startswith("spconv"):
                    m.training = True
                    _n_spconv += 1
            if _n_spconv == 0:
                logger.warning("[tune_encoder] no spconv modules found to set train mode")
            # PIN the module in eval. leo_trainer.py:223 calls self.model.train()
            # at the start of every epoch and that propagates recursively; without
            # this the LangPretrainer outer segmentor would flip to training=True
            # and take its pretrain lang_feat branch instead of the inference one,
            # and the per-module spconv flags set just above would be overwritten.
            # Eval mode does NOT block gradients (it only affects BN/dropout), so
            # the encoder still trains.
            self.train = disabled_train
            logger.info(f"[tune_encoder] unfroze encoder+embedding: {_t} tensors, "
                        f"{_n/1e6:.2f}M params ({_n_spconv} spconv modules in train mode)")

    def forward_normal(self, obj_pcds, scene_id=None,obj_locs=None, infonce_needed=True):
        if self.chorus:
            return self.forward_chorus(obj_pcds, scene_id, obj_locs, infonce_needed)
        else:
            return self.forward_scenesplat(obj_pcds, scene_id, obj_locs, infonce_needed)
        

    
    
    
    def aggregate_multiscale_features_loc(self, obj_locs, infonce_needed):
        """
        Same as before, but now also extracts:
    
        gt_feats_dict   : dict { 'enc0'…'enc4' : [B, feat_dim] }
            The multi-scale feature of the *single GT voxel* nearest to obj_loc,
            at each encoder level independently.  The GT voxel is identified at
            enc4 level (coarsest) and the corresponding enc0..enc3 features are
            fetched via the pooling-inverse chain.
    
        other_feats_dict: dict { 'enc0'…'enc4' : [B, N_other, feat_dim] }
            Features of N_other randomly sampled voxels that are NOT the GT voxel,
            at each encoder level.  Used as negatives in the alignment loss.
    
        Everything else (out_features_concat, batch4, coord4) is unchanged.
        """
        feat0, batch0, coord0, _    = self.hidden_states['enc0']
        feat1, batch1, _,     inv1  = self.hidden_states['enc1']
        feat2, batch2, _,     inv2  = self.hidden_states['enc2']
        feat3, batch3, _,     inv3  = self.hidden_states['enc3']
        feat4, batch4, coord4, inv4 = self.hidden_states['enc4']
    
        device = feat0.device
        
        if not infonce_needed:
            return feat4, batch4, coord4, None, None
    
        enc0_to_enc4 = build_enc0_to_enc4_map(self.hidden_states)
        enc0_to_enc1 = inv1
        enc0_to_enc2 = inv2[enc0_to_enc1]
        enc0_to_enc3 = inv3[enc0_to_enc2]
    
        obj_locs_tensor, min_range, max_range = obj_locs
        min_range_t = min_range.to(device)
        max_range_t = max_range.to(device)
    
        # Normalise enc4 coords to [0, 1000] — same space as obj_loc queries
        min_range_enc4 = min_range_t[batch4.view(-1)]
        max_range_enc4 = max_range_t[batch4.view(-1)]
        coord4_1000 = (coord4 - min_range_enc4) * 1000 \
                    / (max_range_enc4 - min_range_enc4).clamp(min=1e-6)
    
        voxels_per_batch = torch.bincount(batch4)   # [B]
        B = voxels_per_batch.shape[0]
    
        # ── per-level feature tensors and negatives ───────────────────────────────
        level_names  = ['enc0', 'enc1', 'enc2', 'enc3', 'enc4']
        level_feats  = [feat0,  feat1,  feat2,  feat3,  feat4 ]
        level_batch  = [batch0, batch1, batch2, batch3, batch4]
        level_invs   = [
            enc0_to_enc1,                       # enc0 → enc1
            inv2[inv1],                         # enc0 → enc2  (reuse chain)
            enc0_to_enc3,                       # enc0 → enc3
            inv4[enc0_to_enc3],                 # enc0 → enc4
            enc0_to_enc4,                       # enc0 → enc4  (same, kept for clarity)
        ]
        # For enc1..enc4 we need enc_k → enc4 maps (to find which enc_k voxels
        # belong to the GT enc4 voxel).
        # We build these lazily below per level.
    
        # Storage: one row per batch element
        gt_feats_dict    = {n: [] for n in level_names}
        other_feats_dict = {n: [] for n in level_names}
    
        # ── main loop (your original logic, extended) ─────────────────────────────
        out_features_concat = {0: [], 1: [], 2: []}
        voxel_tracker = 0
        batch_id      = 0
    
        for voxel_num_enc4, obj_loc in zip(voxels_per_batch, obj_locs_tensor):
            out_features = {0: [], 1: [], 2: []}
    
            start_voxel = voxel_tracker
            end_voxel   = voxel_num_enc4 + voxel_tracker
            batch_mask4 = (batch4 == batch_id)           # [N4_batch] bool
    
            # ── Find the GT enc4 voxel ────────────────────────────────────────────
            if obj_loc[0] >= 0:
                # Valid location: find nearest enc4 voxel in normalised space
                k = coord4_1000[batch_mask4]             # [N4_batch, 3]
                idx_local = ((k - obj_loc) ** 2).sum(dim=1).argmin()
    
                # Global enc4 index of the GT voxel
                global_enc4_indices = batch_mask4.nonzero(as_tuple=True)[0]
                gt_enc4_global = global_enc4_indices[idx_local].item()
    
                start_voxel = gt_enc4_global
                end_voxel   = gt_enc4_global + 1
    
            # ── Extract GT features at every encoder level ────────────────────────
            # Strategy: find all enc0 points that belong to the GT enc4 voxel,
            # then use the chain to get their features at each level.
            # This gives us the *same spatial region* at different resolutions.
            gt_enc4_id = start_voxel   # global enc4 id of the GT voxel
    
            # enc0 points inside this GT enc4 voxel, for this batch element
            gt_enc0_mask = (enc0_to_enc4 == gt_enc4_id) & (batch0 == batch_id)
            gt_enc0_idx  = gt_enc0_mask.nonzero(as_tuple=True)[0]     # [M_gt]
    
            if gt_enc0_idx.numel() == 0:
                # Edge case: no enc0 points found — use a zero vector placeholder
                for name, feat in zip(level_names, level_feats):
                    d = feat.shape[-1]
                    gt_feats_dict[name].append(feat.new_zeros(d))
                    other_feats_dict[name].append(feat.new_zeros(_N_OTHER, d))
            else:
                # GT features per level: mean-pool all enc0 descendants
                # (they all map to the same enc_k voxel via the chain, so mean
                # is equivalent to just taking the enc_k feature directly)
                #gt_enc1_idx = enc0_to_enc1[gt_enc0_idx]               # [M_gt] → enc1
                #gt_enc2_idx = enc0_to_enc2[gt_enc0_idx]               # [M_gt] → enc2
                #gt_enc3_idx = enc0_to_enc3[gt_enc0_idx]               # [M_gt] → enc3
                gt_enc4_idx = enc0_to_enc4[gt_enc0_idx]               # [M_gt] → enc4 (all == gt_enc4_id)
    
                # For enc0 we mean-pool the raw fine features
                #gt_feats_dict['enc0'].append(feat0[gt_enc0_idx].mean(dim=0))   # [d0]
                # For enc1..enc4 all indices in the GT voxel resolve to the same
                # parent so mean == the parent feature — just take [0]
                #gt_feats_dict['enc1'].append(feat1[gt_enc1_idx[0]])            # [d1]
                #gt_feats_dict['enc2'].append(feat2[gt_enc2_idx[0]])            # [d2]
                #gt_feats_dict['enc3'].append(feat3[gt_enc3_idx[0]])            # [d3]
                gt_feats_dict['enc4'].append(feat4[gt_enc4_idx[0]])            # [d4]
    
                # ── Other (non-GT) voxels as negatives ────────────────────────────
                # At enc4 level: all voxels in this batch element except the GT one
                non_gt_enc4_global = global_enc4_indices[
                    global_enc4_indices != gt_enc4_global
                ]                                                      # [N4_batch - 1]
    
                n_sample = min(_N_OTHER, non_gt_enc4_global.numel())
    
                if n_sample == 0:
                    # Degenerate scene with only one enc4 voxel
                    for name, feat in zip(level_names, level_feats):
                        other_feats_dict[name].append(feat.new_zeros(_N_OTHER, feat.shape[-1]))
                else:
                    # Random sample without replacement (prefer voxels near the GT
                    # for hard negatives — sort by distance, take closest n_sample)
                    if non_gt_enc4_global.numel() > _N_OTHER:
                        dists_other = (
                            (coord4_1000[non_gt_enc4_global] - obj_loc) ** 2
                        ).sum(dim=1)
                        _, hard_order = dists_other.sort()             # ascending = hardest first
                        non_gt_enc4_global = non_gt_enc4_global[hard_order[:_N_OTHER]]
    
                    # For each sampled enc4 voxel, get features at every level
                    # by finding one enc0 representative and traversing up
                    other_enc0_mask = (
                        enc0_to_enc4.unsqueeze(1) == non_gt_enc4_global.unsqueeze(0)
                    ).any(dim=1) & (batch0 == batch_id)               # [N0] bool
    
                    # Group enc0 points by their enc4 parent so we can mean-pool per voxel
                    other_enc0_idx = other_enc0_mask.nonzero(as_tuple=True)[0]  # [M_other]
                    parent_ids     = enc0_to_enc4[other_enc0_idx]               # [M_other]
    
                    for name, feat_all, enc0_to_level in zip(
                        level_names,
                        level_feats,
                        [
                            # mapping: enc0_idx → feature index at each level
                            other_enc0_idx,              # enc0: direct
                            enc0_to_enc1[other_enc0_idx],
                            enc0_to_enc2[other_enc0_idx],
                            enc0_to_enc3[other_enc0_idx],
                            enc0_to_enc4[other_enc0_idx],
                        ]
                    ):
                        d = feat_all.shape[-1]
                        # Mean-pool within each enc4 group → one vector per sampled voxel
                        # Use scatter_reduce over enc4 parent id (re-indexed 0..n_sample-1)
                        _, inv_map = torch.unique(parent_ids, return_inverse=True)
                        n_groups   = inv_map.max().item() + 1
                        pooled     = torch.zeros(n_groups, d, device=device, dtype=feat_all.dtype)
                        counts     = torch.zeros(n_groups, 1, device=device, dtype=feat_all.dtype)
                        src_feats  = feat_all[enc0_to_level]           # [M_other, d]
                        pooled.scatter_add_(0, inv_map.unsqueeze(-1).expand_as(src_feats), src_feats)
                        counts.scatter_add_(0, inv_map.unsqueeze(-1),
                                            torch.ones(len(inv_map), 1, device=device,
                                                    dtype=feat_all.dtype))
                        pooled = pooled / counts.clamp(min=1)          # [n_groups, d]
    
                        # Pad to fixed _N_OTHER if fewer voxels than requested
                        if pooled.size(0) < _N_OTHER:
                            pad = pooled.new_zeros(_N_OTHER - pooled.size(0), d)
                            pooled = torch.cat([pooled, pad], dim=0)
    
                        other_feats_dict[name].append(pooled[:_N_OTHER])    # [_N_OTHER, d]
            voxel_tracker += voxels_per_batch[batch_id]
            batch_id += 1
        
        # ── Stack across batch ────────────────────────────────────────────────────
        # gt_feats_dict:    { level: list[B tensors of shape (d,)] }
        #               →   { level: [B, d] }
        # other_feats_dict: { level: list[B tensors of shape (_N_OTHER, d)] }
        #               →   { level: [B, _N_OTHER, d] }
        for name in ["enc4"]:
            gt_feats_dict[name]    = torch.stack(gt_feats_dict[name],    dim=0)  # [B, d]
            other_feats_dict[name] = torch.stack(other_feats_dict[name], dim=0)  # [B, N_other, d]

   
        return (
            feat4,
            batch4,
            coord4,
            gt_feats_dict["enc4"],      # NEW: { 'enc0'..'enc4': [B, d_level] }
            other_feats_dict["enc4"],   # NEW: { 'enc0'..'enc4': [B, N_other, d_level] }
        )
    
    def aggregate_multiscale_features_loc_scenesplat(self, obj_locs, infonce_needed, max_others=32):
        """
        Same as before, but now also extracts:
    
        gt_feats_dict   : dict { 'enc0'…'enc4' : [B, feat_dim] }
            The multi-scale feature of the *single GT voxel* nearest to obj_loc,
            at each encoder level independently.  The GT voxel is identified at
            enc4 level (coarsest) and the corresponding enc0..enc3 features are
            fetched via the pooling-inverse chain.
    
        other_feats_dict: dict { 'enc0'…'enc4' : [B, N_other, feat_dim] }
            Features of N_other randomly sampled voxels that are NOT the GT voxel,
            at each encoder level.  Used as negatives in the alignment loss.
    
        Everything else (out_features_concat, batch4, coord4) is unchanged.
        """
        
        feat4, batch4, coord4 = self.hidden_states['enc3']


        if not infonce_needed:
            return feat4, batch4, coord4, None, None

        # obj_locs queries live in the [0,1000] normalised frame, but enc3 coord4 is
        # world/metric — bring coord4 into [0,1000] before nearest-voxel matching
        # (mirrors aggregate_multiscale_features_loc). Skip sentinel (<0) queries.
        obj_locs_tensor, min_range, max_range = obj_locs
        obj_locs_tensor = obj_locs_tensor.to(feat4.device).float()
        min_range_enc = min_range.to(feat4.device).float()[batch4.view(-1)]
        max_range_enc = max_range.to(feat4.device).float()[batch4.view(-1)]
        # NB: keep world-frame coord4 for the return value (callers re-normalise it);
        # only the matching below uses the [0,1000] version.
        coord4_1000 = (coord4 - min_range_enc) * 1000 \
            / (max_range_enc - min_range_enc).clamp(min=1e-6)

        b = obj_locs_tensor.shape[0]
        d = feat4.shape[1]
        gt_feats = torch.zeros(b, d, device=feat4.device, dtype=feat4.dtype)
        other_feats = torch.zeros(b, max_others, d, device=feat4.device, dtype=feat4.dtype)

        for i in range(b):
            if obj_locs_tensor[i, 0] < 0:          # invalid/padded query -> leave zeros
                continue
            mask = (batch4 == i)
            feats_i = feat4[mask]
            coords_i = coord4_1000[mask]

            dists = torch.norm(coords_i - obj_locs_tensor[i], dim=-1)
            gt_idx = torch.argmin(dists)
            
            gt_feats[i] = feats_i[gt_idx]
            
            other_mask = torch.ones(feats_i.shape[0], dtype=torch.bool, device=feat4.device)
            other_mask[gt_idx] = False
            others = feats_i[other_mask]  # [Ni-1, d]
            
            n = min(others.shape[0], max_others)
            other_feats[i, :n] = others[:n]
        
    
        
        return (
            feat4,
            batch4,
            coord4,
            gt_feats,      # NEW: { 'enc0'..'enc4': [B, d_level] }
            other_feats,   # NEW: { 'enc0'..'enc4': [B, N_other, d_level] }
        )
    
   
    def aggregate_multiscale_features_loc_chorus(self, obj_locs, infonce_needed, max_others=32):
        """
        Same as before, but now also extracts:
    
        gt_feats_dict   : dict { 'enc0'…'enc4' : [B, feat_dim] }
            The multi-scale feature of the *single GT voxel* nearest to obj_loc,
            at each encoder level independently.  The GT voxel is identified at
            enc4 level (coarsest) and the corresponding enc0..enc3 features are
            fetched via the pooling-inverse chain.
    
        other_feats_dict: dict { 'enc0'…'enc4' : [B, N_other, feat_dim] }
            Features of N_other randomly sampled voxels that are NOT the GT voxel,
            at each encoder level.  Used as negatives in the alignment loss.
    
        Everything else (out_features_concat, batch4, coord4) is unchanged.
        """
        
        feat4, batch4, coord4, _ = self.hidden_states['enc4']
    
        
        if not infonce_needed:
            return feat4, batch4, coord4, None, None
        
        b = obj_locs.shape[0]
        d = feat4.shape[1]
        gt_feats = torch.zeros(b, d, device=feat4.device, dtype=feat4.dtype)
        other_feats = torch.zeros(b, max_others, d, device=feat4.device, dtype=feat4.dtype)
    
        for i in range(b):
            mask = (batch4 == i)
            feats_i = feat4[mask]
            coords_i = coord4[mask]
            
            dists = torch.norm(coords_i - obj_locs[i], dim=-1)
            gt_idx = torch.argmin(dists)
            
            gt_feats[i] = feats_i[gt_idx]
            
            other_mask = torch.ones(feats_i.shape[0], dtype=torch.bool, device=feat4.device)
            other_mask[gt_idx] = False
            others = feats_i[other_mask]  # [Ni-1, d]
            
            n = min(others.shape[0], max_others)
            other_feats[i, :n] = others[:n]
        
    
        
        return (
            feat4,
            batch4,
            coord4,
            gt_feats,      # NEW: { 'enc0'..'enc4': [B, d_level] }
            other_feats,   # NEW: { 'enc0'..'enc4': [B, N_other, d_level] }
        )
    
   
    def aggregate_multiscale_features_loc_multilayer(self, obj_locs, infonce_needed):
        """
        Same as before, but now also extracts:
    
        gt_feats_dict   : dict { 'enc0'…'enc4' : [B, feat_dim] }
            The multi-scale feature of the *single GT voxel* nearest to obj_loc,
            at each encoder level independently.  The GT voxel is identified at
            enc4 level (coarsest) and the corresponding enc0..enc3 features are
            fetched via the pooling-inverse chain.
    
        other_feats_dict: dict { 'enc0'…'enc4' : [B, N_other, feat_dim] }
            Features of N_other randomly sampled voxels that are NOT the GT voxel,
            at each encoder level.  Used as negatives in the alignment loss.
    
        Everything else (out_features_concat, batch4, coord4) is unchanged.
        """
        feat0, batch0, coord0, _    = self.hidden_states['enc0']
        feat1, batch1, _,     inv1  = self.hidden_states['enc1']
        feat2, batch2, _,     inv2  = self.hidden_states['enc2']
        feat3, batch3, coord3,     inv3  = self.hidden_states['enc3']
        feat4, batch4, coord4, inv4 = self.hidden_states['enc4']
        
        if not infonce_needed:
            f3 = feat3
            f4 = feat4[inv4]
            out= torch.cat([f3, f4],         dim=1)
            return (
                out,
                batch3,
                coord3,
                None,      # NEW: { 'enc0'..'enc4': [B, d_level] }
                None,   # NEW: { 'enc0'..'enc4': [B, N_other, d_level] }
            )
        
    
        device = feat0.device
    
        enc0_to_enc4 = build_enc0_to_enc4_map(self.hidden_states)
        enc0_to_enc1 = inv1
        enc0_to_enc2 = inv2[enc0_to_enc1]
        enc0_to_enc3 = inv3[enc0_to_enc2]
    
        obj_locs_tensor, min_range, max_range = obj_locs
        min_range_t = min_range.to(device)
        max_range_t = max_range.to(device)
    
        # Normalise enc4 coords to [0, 1000] — same space as obj_loc queries
        min_range_enc4 = min_range_t[batch4.view(-1)]
        max_range_enc4 = max_range_t[batch4.view(-1)]
        coord4_1000 = (coord4 - min_range_enc4) * 1000 \
                    / (max_range_enc4 - min_range_enc4).clamp(min=1e-6)
    
        voxels_per_batch = torch.bincount(batch4)   # [B]
        B = voxels_per_batch.shape[0]
    
        # ── per-level feature tensors and negatives ───────────────────────────────
        level_names  = ['enc0', 'enc1', 'enc2', 'enc3', 'enc4']
        level_feats  = [feat0,  feat1,  feat2,  feat3,  feat4 ]
        level_batch  = [batch0, batch1, batch2, batch3, batch4]
        level_invs   = [
            enc0_to_enc1,                       # enc0 → enc1
            inv2[inv1],                         # enc0 → enc2  (reuse chain)
            enc0_to_enc3,                       # enc0 → enc3
            inv4[enc0_to_enc3],                 # enc0 → enc4
            enc0_to_enc4,                       # enc0 → enc4  (same, kept for clarity)
        ]
        # For enc1..enc4 we need enc_k → enc4 maps (to find which enc_k voxels
        # belong to the GT enc4 voxel).
        # We build these lazily below per level.
    
        # Storage: one row per batch element
        gt_feats_dict    = {n: [] for n in level_names}
        other_feats_dict = {n: [] for n in level_names}
    
        # ── main loop (your original logic, extended) ─────────────────────────────
        out_features_concat = {0: [], 1: [], 2: []}
        voxel_tracker = 0
        batch_id      = 0
    
        for voxel_num_enc4, obj_loc in zip(voxels_per_batch, obj_locs_tensor):
            out_features = {0: [], 1: [], 2: []}
    
            start_voxel = voxel_tracker
            end_voxel   = voxel_num_enc4 + voxel_tracker
            batch_mask4 = (batch4 == batch_id)           # [N4_batch] bool
    
            # ── Find the GT enc4 voxel ────────────────────────────────────────────
            if obj_loc[0] >= 0:
                # Valid location: find nearest enc4 voxel in normalised space
                k = coord4_1000[batch_mask4]             # [N4_batch, 3]
                idx_local = ((k - obj_loc) ** 2).sum(dim=1).argmin()
    
                # Global enc4 index of the GT voxel
                global_enc4_indices = batch_mask4.nonzero(as_tuple=True)[0]
                gt_enc4_global = global_enc4_indices[idx_local].item()
    
                start_voxel = gt_enc4_global
                end_voxel   = gt_enc4_global + 1
    
            # ── Extract GT features at every encoder level ────────────────────────
            # Strategy: find all enc0 points that belong to the GT enc4 voxel,
            # then use the chain to get their features at each level.
            # This gives us the *same spatial region* at different resolutions.
            gt_enc4_id = start_voxel   # global enc4 id of the GT voxel
    
            # enc0 points inside this GT enc4 voxel, for this batch element
            gt_enc0_mask = (enc0_to_enc4 == gt_enc4_id) & (batch0 == batch_id)
            gt_enc0_idx  = gt_enc0_mask.nonzero(as_tuple=True)[0]     # [M_gt]
    
            if gt_enc0_idx.numel() == 0:
                # Edge case: no enc0 points found — use a zero vector placeholder
                for name, feat in zip(level_names, level_feats):
                    d = feat.shape[-1]
                    gt_feats_dict[name].append(feat.new_zeros(d))
                    other_feats_dict[name].append(feat.new_zeros(_N_OTHER, d))
            else:
                # GT features per level: mean-pool all enc0 descendants
                # (they all map to the same enc_k voxel via the chain, so mean
                # is equivalent to just taking the enc_k feature directly)
                #gt_enc1_idx = enc0_to_enc1[gt_enc0_idx]               # [M_gt] → enc1
                #gt_enc2_idx = enc0_to_enc2[gt_enc0_idx]               # [M_gt] → enc2
                gt_enc3_idx = enc0_to_enc3[gt_enc0_idx]               # [M_gt] → enc3
                gt_enc4_idx = enc0_to_enc4[gt_enc0_idx]               # [M_gt] → enc4 (all == gt_enc4_id)
    
                # For enc0 we mean-pool the raw fine features
                #gt_feats_dict['enc0'].append(feat0[gt_enc0_idx].mean(dim=0))   # [d0]
                # For enc1..enc4 all indices in the GT voxel resolve to the same
                # parent so mean == the parent feature — just take [0]
                #gt_feats_dict['enc1'].append(feat1[gt_enc1_idx[0]])            # [d1]
                #gt_feats_dict['enc2'].append(feat2[gt_enc2_idx[0]])            # [d2]
                gt_feats_dict['enc3'].append(feat3[gt_enc3_idx[0]])            # [d3]
                gt_feats_dict['enc4'].append(feat4[gt_enc4_idx[0]])            # [d4]
    
                # ── Other (non-GT) voxels as negatives ────────────────────────────
                # At enc4 level: all voxels in this batch element except the GT one
                non_gt_enc4_global = global_enc4_indices[
                    global_enc4_indices != gt_enc4_global
                ]                                                      # [N4_batch - 1]
    
                n_sample = min(_N_OTHER, non_gt_enc4_global.numel())
    
                if n_sample == 0:
                    # Degenerate scene with only one enc4 voxel
                    for name, feat in zip(level_names, level_feats):
                        other_feats_dict[name].append(feat.new_zeros(_N_OTHER, feat.shape[-1]))
                else:
                    # Random sample without replacement (prefer voxels near the GT
                    # for hard negatives — sort by distance, take closest n_sample)
                    if non_gt_enc4_global.numel() > _N_OTHER:
                        dists_other = (
                            (coord4_1000[non_gt_enc4_global] - obj_loc) ** 2
                        ).sum(dim=1)
                        _, hard_order = dists_other.sort()             # ascending = hardest first
                        non_gt_enc4_global = non_gt_enc4_global[hard_order[:_N_OTHER]]
    
                    # For each sampled enc4 voxel, get features at every level
                    # by finding one enc0 representative and traversing up
                    other_enc0_mask = (
                        enc0_to_enc4.unsqueeze(1) == non_gt_enc4_global.unsqueeze(0)
                    ).any(dim=1) & (batch0 == batch_id)               # [N0] bool
    
                    # Group enc0 points by their enc4 parent so we can mean-pool per voxel
                    other_enc0_idx = other_enc0_mask.nonzero(as_tuple=True)[0]  # [M_other]
                    parent_ids     = enc0_to_enc4[other_enc0_idx]               # [M_other]
    
                    for name, feat_all, enc0_to_level in zip(
                        level_names,
                        level_feats,
                        [
                            # mapping: enc0_idx → feature index at each level
                            other_enc0_idx,              # enc0: direct
                            enc0_to_enc1[other_enc0_idx],
                            enc0_to_enc2[other_enc0_idx],
                            enc0_to_enc3[other_enc0_idx],
                            enc0_to_enc4[other_enc0_idx],
                        ]
                    ):
                        d = feat_all.shape[-1]
                        # Mean-pool within each enc4 group → one vector per sampled voxel
                        # Use scatter_reduce over enc4 parent id (re-indexed 0..n_sample-1)
                        _, inv_map = torch.unique(parent_ids, return_inverse=True)
                        n_groups   = inv_map.max().item() + 1
                        pooled     = torch.zeros(n_groups, d, device=device, dtype=feat_all.dtype)
                        counts     = torch.zeros(n_groups, 1, device=device, dtype=feat_all.dtype)
                        src_feats  = feat_all[enc0_to_level]           # [M_other, d]
                        pooled.scatter_add_(0, inv_map.unsqueeze(-1).expand_as(src_feats), src_feats)
                        counts.scatter_add_(0, inv_map.unsqueeze(-1),
                                            torch.ones(len(inv_map), 1, device=device,
                                                    dtype=feat_all.dtype))
                        pooled = pooled / counts.clamp(min=1)          # [n_groups, d]
    
                        # Pad to fixed _N_OTHER if fewer voxels than requested
                        if pooled.size(0) < _N_OTHER:
                            pad = pooled.new_zeros(_N_OTHER - pooled.size(0), d)
                            pooled = torch.cat([pooled, pad], dim=0)
    
                        other_feats_dict[name].append(pooled[:_N_OTHER])    # [_N_OTHER, d]
            voxel_tracker += voxels_per_batch[batch_id]
            batch_id += 1
        
        # ── Original out_features_concat logic (unchanged) ────────────────────

            #f0 = feat0[candidates]
            #f1 = feat1[enc0_to_enc1[candidates]]
            #f2 = feat2[enc0_to_enc2[candidates]]
        f3 = feat3
        f4 = feat4[inv4]
        
        
        
        
        # ── Stack across batch ────────────────────────────────────────────────────
        # gt_feats_dict:    { level: list[B tensors of shape (d,)] }
        #               →   { level: [B, d] }
        # other_feats_dict: { level: list[B tensors of shape (_N_OTHER, d)] }
        #               →   { level: [B, _N_OTHER, d] }
        for name in ["enc4"]:
            gt_feats_dict[name]    = torch.cat([torch.stack(gt_feats_dict["enc3"],dim=0), torch.stack(gt_feats_dict["enc4"],dim=0)],dim=1)  # [B, d]
            other_feats_dict[name]    = torch.cat([torch.stack(other_feats_dict["enc3"],dim=0), torch.stack(other_feats_dict["enc4"],dim=0)],dim=2)  # [B, d]

        '''
        gt_feats_list = {0: [], 1: [], 2: []}
        gt_feats_list[0] = torch.cat([gt_feats_dict["enc0"], gt_feats_dict["enc1"], gt_feats_dict["enc2"], gt_feats_dict["enc3"], gt_feats_dict["enc4"]], dim=1)
        gt_feats_list[1] = torch.cat([gt_feats_dict["enc1"], gt_feats_dict["enc2"], gt_feats_dict["enc3"], gt_feats_dict["enc4"]],     dim=1)
        gt_feats_list[2] = torch.cat([gt_feats_dict["enc2"], gt_feats_dict["enc3"], gt_feats_dict["enc4"]],         dim=1)
        other_feats_list = {0: [], 1: [], 2: []}
        other_feats_list[0] = torch.cat([other_feats_dict["enc0"], other_feats_dict["enc1"], other_feats_dict["enc2"], other_feats_dict["enc3"], other_feats_dict["enc4"]], dim=1)
        other_feats_list[1] = torch.cat([other_feats_dict["enc1"], other_feats_dict["enc2"], other_feats_dict["enc3"], other_feats_dict["enc4"]],     dim=1)
        other_feats_list[2] = torch.cat([other_feats_dict["enc2"], other_feats_dict["enc3"], other_feats_dict["enc4"]],         dim=1)
        '''
        return (
            out,
            batch3,
            coord3,
            gt_feats_dict["enc4"],      # NEW: { 'enc0'..'enc4': [B, d_level] }
            other_feats_dict["enc4"],   # NEW: { 'enc0'..'enc4': [B, N_other, d_level] }
        )
    
    def forward_chorus(self, obj_pcds, scene_id, obj_locs, infonce_needed):
        # obj_pcds: (batch_size, num_objs, num_points, 6)
        self.hidden_states = {}  # clear previous run
        #obj_embeds = self.pcd_net(obj_pcds)
        self.pcd_net(obj_pcds)
        # hidden_states is now populated by hooks
        # e.g. self.hidden_states = {
        #   'enc0': (feat[N1, 48],  batch[N]),
        #   'enc1': (feat[N2, 96],  batch[N]),
        #   'enc2': (feat[N3, 192], batch[N]),
        #   'enc3': (feat[N4, 384], batch[N]),
        #   'enc4': (feat[N5, 512], batch[N]),
        # }
        
        # concat all scales → [N, 1232]
        # add self.aggregate_multiscale_features_loc(obj_pcds["obj_locs"])
        '''
        if self.out_dim_pcdModule != 512:
            (multi_scale_feat,
                        batch_ids,
                        coord,
                        gt_feats_dict,
                        other_feats_dict) = self.aggregate_multiscale_features_loc_multilayer(obj_locs, infonce_needed)        
        else:
            #multi_scale_feat, batch_ids, coord = self.hidden_states["enc4"][:3]  # just take enc4 features if they already match the expected dim
            (multi_scale_feat,
                        batch_ids,
                        coord,
                        gt_feats_dict,
                        other_feats_dict) = self.aggregate_multiscale_features_loc(obj_locs,infonce_needed) 
        if self.projectors is not None:
            multi_scale_feat = self.projectors(multi_scale_feat)
        '''
        
        (multi_scale_feat,
                        batch_ids,
                        coord,
                        gt_feats_dict,
                        other_feats_dict) = self.aggregate_multiscale_features_loc_chorus(obj_locs,infonce_needed)
        lang = multi_scale_feat #  # dummy: project the same features through both heads
        #breakpoint()
        #return obj_embeds, 
        return lang, batch_ids, coord, self.hidden_states,  gt_feats_dict, other_feats_dict

    def forward_scenesplat(self, obj_pcds, scene_id, obj_locs, infonce_needed):
        # obj_pcds: (batch_size, num_objs, num_points, 6)
        self.hidden_states = {}  # clear previous run
        #obj_embeds = self.pcd_net(obj_pcds)
        _ = self.pcd_net(obj_pcds, scene_id=0)
        
        (multi_scale_feat,
            batch_ids,
            coord,
            gt_feats_dict,
            other_feats_dict) = self.aggregate_multiscale_features_loc_scenesplat(obj_locs,infonce_needed)
        
        lang = multi_scale_feat #  # dummy: project the same features through both heads
        #breakpoint()
        #return obj_embeds, 
        return lang, batch_ids, coord, self.hidden_states,  gt_feats_dict, other_feats_dict

    def _dispatch(self, obj_pcds, scene_id=None, obj_locs=None, infonce_needed=True):
        """Backbone forward, WITHOUT any no_grad decoration. Shared by the frozen
        and encoder-tuning paths so the two cannot drift apart."""
        if isinstance(obj_pcds, dict):
            if self.chorus:
                return self.forward_chorus(obj_pcds, scene_id, obj_locs, infonce_needed)
            else:
                return self.forward_scenesplat(obj_pcds, scene_id, obj_locs, infonce_needed)
        else:
            return self.forward_normal(obj_pcds, scene_id, obj_locs, infonce_needed)

    @torch.no_grad()
    def forward_frozen(self, obj_pcds, scene_id=None, obj_locs=None, infonce_needed=True):
        return self._dispatch(obj_pcds, scene_id, obj_locs, infonce_needed)

    def forward(self, obj_pcds, scene_id=None, obj_locs=None, infonce_needed=True):
        # tune_encoder takes precedence over freeze: it needs the SAME scenesplat
        # path (enc3 hook) as the frozen route, just with autograd enabled.
        # Setting freeze=false instead would fall through to forward_normal(), a
        # different code path that never calls forward_scenesplat().
        if getattr(self, 'tune_encoder', False):
            return self._dispatch(obj_pcds, scene_id, obj_locs, infonce_needed)
        if self.freeze:
            return self.forward_frozen(obj_pcds, scene_id, obj_locs, infonce_needed)

        else:
            return self.forward_normal(obj_pcds, scene_id, obj_locs, infonce_needed)

    # ########################################################
    # ########################################################
    # #### SceneSplat config and model builders
    # ########################################################
    
    # def scenesplat_config_parser(file_path, options):
    #     # config name protocol: dataset_name/model_name-exp_name
    #     if os.path.isfile(file_path):
    #         cfg = Config.fromfile(file_path)
    #     else:
    #         sep = file_path.find("-")
    #         cfg = Config.fromfile(os.path.join(file_path[:sep], file_path[sep + 1 :]))
        
    #     if options is not None:
    #         cfg.merge_from_dict(options)
    
    #     if cfg.seed is None:
    #         cfg.seed = get_random_seed()
    
    #     cfg.data.train.loop = cfg.epoch // cfg.eval_epoch
    
    #     os.makedirs(os.path.join(cfg.save_path, "model"), exist_ok=True)
    #     if not cfg.resume:
    #         cfg.dump(os.path.join(cfg.save_path, "config.py"))
    #     return cfg
