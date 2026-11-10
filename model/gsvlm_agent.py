import math
import os
os.environ["TORCH_ATTENTION_BACKEND"] = "math"
os.environ["DISABLE_FLEX_ATTENTION"] = "1"
import torch
import torch.nn as nn
import torch.nn.functional as F
from accelerate.logging import get_logger
from einops import rearrange
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoModel, AutoTokenizer, LlamaForCausalLM, LlamaTokenizer, PreTrainedTokenizerFast, AutoProcessor, AutoConfig,Qwen3VLForConditionalGeneration
try:
    # Only needed when vision3d.qwen35=True; absent in older transformers.
    from transformers import Qwen3_5ForCausalLM
except ImportError:
    Qwen3_5ForCausalLM = None
from typing import Optional

from model.build import build_module


import torch
import torch.nn as nn
import torch.nn.functional as F

from dataclasses import dataclass

from peft import LoraConfig, get_peft_model
from transformers import (Qwen3VLForConditionalGeneration,)

from transformers.modeling_outputs import ModelOutput

import numpy as np
import re

from model.build import build_module
import numpy as np

import json

logger = get_logger(__name__)


"""
Refactored loc, small loc extractor
AND 
3. SpatialAttention

"""



def build_3d_rope_freqs(
    locs:      torch.Tensor,   # [B, N, 3] in [0, 1000]
    head_dim:  int,
    base:      float = 10000.0,
    device:    torch.device = None,
) -> torch.Tensor:             # [B, N, head_dim] complex
    """
    Builds per-voxel rotation factors for 3D RoPE.
    head_dim must be divisible by 6 (2 per axis × 3 axes).
    """
    assert head_dim % 6 == 0, "head_dim must be divisible by 6 for 3D RoPE"
    dim_per_axis = head_dim // 6   # number of frequency pairs per axis

    # Frequency bands — same as standard RoPE but per axis
    i      = torch.arange(dim_per_axis, device=device).float()
    freqs  = 1.0 / (base ** (2 * i / head_dim))               # [dim_per_axis]

    # Normalize locations to [0, 1]
    locs_n = locs / 1000.0                                     # [B, N, 3]

    # For each axis, outer product with frequencies
    # locs_n[..., axis]: [B, N] × freqs: [dim_per_axis] → [B, N, dim_per_axis]
    x_freqs = locs_n[..., 0].unsqueeze(-1) * freqs             # [B, N, dim_per_axis]
    y_freqs = locs_n[..., 1].unsqueeze(-1) * freqs
    z_freqs = locs_n[..., 2].unsqueeze(-1) * freqs

    # Concatenate all axes → [B, N, dim_per_axis * 3]
    all_freqs = torch.cat([x_freqs, y_freqs, z_freqs], dim=-1) # [B, N, head_dim//2]

    # Convert to complex rotation factors e^(i * theta)
    return torch.polar(
        torch.ones_like(all_freqs),
        all_freqs,
    )                                                           # [B, N, head_dim//2] complex


def apply_3d_rope(
    x:     torch.Tensor,       # [B, H, N, head_dim] real
    freqs: torch.Tensor,       # [B, N, head_dim//2] complex
) -> torch.Tensor:             # [B, H, N, head_dim] real
    """
    Applies 3D RoPE rotation to queries or keys.
    """
    B, H, N, D = x.shape

    # View as complex: [B, H, N, D//2] complex
    x_complex = torch.view_as_complex(
        x.float().reshape(B, H, N, D // 2, 2)
    )

    # freqs: [B, N, D//2] → [B, 1, N, D//2] to broadcast over heads
    freqs = freqs.unsqueeze(1)

    # Rotate
    x_rotated = x_complex * freqs                              # [B, H, N, D//2] complex

    # Back to real [B, H, N, D]
    return torch.view_as_real(x_rotated).reshape(B, H, N, D).to(x.dtype)    
class SpatiallyAwareXAttnBlock(nn.Module):
    def __init__(self, query_dim, context_dim, num_heads, dropout=0.0):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim  = query_dim // num_heads
        self.scale     = self.head_dim ** -0.5

        self.norm_q    = nn.LayerNorm(query_dim)
        self.norm_ctx  = nn.LayerNorm(context_dim)
        self.q_proj    = nn.Linear(query_dim,  query_dim, bias=False)
        self.k_proj    = nn.Linear(context_dim, query_dim, bias=False)
        self.v_proj    = nn.Linear(context_dim, query_dim, bias=False)
        self.out_proj  = nn.Linear(query_dim,   query_dim, bias=False)
        self.drop      = nn.Dropout(dropout)

        self.norm_ffn  = nn.LayerNorm(query_dim)
        self.ffn = nn.Sequential(
            nn.Linear(query_dim, query_dim * 4, bias=False),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(query_dim * 4, query_dim, bias=False),
        )

    def _split(self, x):
        B, S, D = x.shape
        return x.view(B, S, self.num_heads, self.head_dim).transpose(1, 2)

    def _merge(self, x):
        return x.transpose(1, 2).reshape(x.size(0), x.size(2), -1)

    def forward(
        self,
        queries:      torch.Tensor,              # [B, N, query_dim]
        context:      torch.Tensor,              # [B, L, context_dim]
        voxel_locs:   torch.Tensor,    # [B, N, 3]
        context_mask: torch.Tensor,
    ) -> torch.Tensor:

        residual = queries
        Q  = self._split(self.q_proj(self.norm_q(queries)))    # [B, H, N, head_dim]
        K_ = self._split(self.k_proj(self.norm_ctx(context)))  # [B, H, L, head_dim]
        V  = self._split(self.v_proj(self.norm_ctx(context)))  # [B, H, L, head_dim]

        # Apply 3D RoPE to queries only — keys are prompt tokens (no 3D position)
        if voxel_locs is not None:
            freqs = build_3d_rope_freqs(
                voxel_locs, self.head_dim, device=queries.device
            )                                                    # [B, N, head_dim//2]
            Q = apply_3d_rope(Q, freqs)                         # [B, H, N, head_dim]
            # Keys are NOT rotated — they are prompt tokens with no 3D position
            # The asymmetry is intentional: Q carries spatial info, K carries semantics
            # Their dot product captures "does this prompt token matter for this location"

        attn_bias = None
        if context_mask is not None:
            attn_bias = (1.0 - context_mask.float())[:, None, None, :] * -1e4

        out = F.scaled_dot_product_attention(
            Q, K_, V,
            attn_mask=attn_bias,
            dropout_p=self.drop.p if self.training else 0.0,
        )                                                        # [B, H, N, head_dim]

        queries = residual + self.out_proj(self._merge(out))
        queries = queries  + self.ffn(self.norm_ffn(queries))
        return queries
   
class LocationTokenExtractor(nn.Module):
    """
    Extracts object-relevant information from the nearest voxel feature,
    conditioned on the queried location.
    
    The location acts as a key that unlocks what to extract from the voxel —
    e.g. "what is the object class at xyz" vs raw voxel content.
    """
    def __init__(self, feat_dim: int, out_dim: int = None, query_dim: int = 512):
        super().__init__()
        out_dim = out_dim or feat_dim

        # Location encoder — produces a conditioning vector
        self.loc_encoder = nn.Sequential(
            nn.Linear(3, query_dim),
            nn.GELU(),
            nn.Linear(query_dim, query_dim),
            nn.LayerNorm(query_dim),
        )

        # Project voxel feat to query_dim
        self.feat_proj = nn.Linear(feat_dim, query_dim, bias=False)

        # Location-conditioned extraction:
        # loc generates gates that select which dimensions of the voxel feat matter
        self.gate = nn.Sequential(
            nn.Linear(query_dim, query_dim),
            nn.Sigmoid(),
        )

        # Fuse gated voxel feat → output
        self.output_proj = nn.Sequential(
            nn.LayerNorm(query_dim),
            nn.Linear(query_dim, out_dim),
            nn.LayerNorm(out_dim),
        )

    def forward(
        self,
        voxel_feats:  torch.Tensor,   # [B, N, feat_dim]
        voxel_locs:   torch.Tensor,   # [B, N, 3]
        target_locs:  torch.Tensor,   # [B, 3]
    ) -> torch.Tensor:                # [B, 1, out_dim]

        B = voxel_feats.size(0)

        # ── 1. Find nearest voxel ──────────────────────────────────────
        diff    = voxel_locs - target_locs.unsqueeze(1)          # [B, N, 3]
        dist_sq = (diff ** 2).sum(dim=-1)                        # [B, N]
        nearest = dist_sq.argmin(dim=-1)                         # [B]

        nearest_feat = voxel_feats[
            torch.arange(B, device=voxel_feats.device), nearest
        ]                                                        # [B, feat_dim]

        # ── 2. Encode location into a conditioning vector ──────────────
        loc_cond = self.loc_encoder(target_locs / 1000.0)       # [B, query_dim]

        # ── 3. Project voxel feat, gate by location conditioning ───────
        # The location tells the extractor which dimensions to focus on
        vox_proj = self.feat_proj(nearest_feat)                  # [B, query_dim]
        gate     = self.gate(loc_cond)                           # [B, query_dim]
        extracted = vox_proj * gate                              # [B, query_dim]

        # ── 4. Project to LLM space ────────────────────────────────────
        return self.output_proj(extracted).unsqueeze(1)          # [B, 1, out_dim]   
    
class LocationTokenExtractorFilm(nn.Module):
    """
    Extracts object-relevant information from the nearest voxel feature,
    conditioned on the queried location via FiLM (Feature-wise Linear Modulation).
    
    The location generates (scale, shift) that affinely transform the voxel
    feature — scale selects which dimensions matter, shift suppresses irrelevant ones.
    """
    def __init__(self, feat_dim: int, out_dim: int = None, query_dim: int = 512):
        super().__init__()
        out_dim = out_dim or feat_dim

        # Location encoder
        self.loc_encoder = nn.Sequential(
            nn.Linear(3, query_dim),
            nn.GELU(),
            nn.Linear(query_dim, query_dim),
            nn.LayerNorm(query_dim),
        )

        # Project voxel feat to query_dim
        self.feat_proj = nn.Linear(feat_dim, query_dim, bias=False)
        self.feat_norm = nn.LayerNorm(query_dim)

        # FiLM: location → (scale, shift) both in query_dim
        # zero-init so it starts as identity (scale=1, shift=0)
        self.film = nn.Linear(query_dim, query_dim * 2)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)

        # Output projection to LLM space
        self.output_proj = nn.Sequential(
            nn.LayerNorm(query_dim),
            nn.Linear(query_dim, out_dim),
            nn.LayerNorm(out_dim),
        )

    def forward(
        self,
        voxel_feats:  torch.Tensor,   # [B, N, feat_dim]
        voxel_locs:   torch.Tensor,   # [B, N, 3]
        target_locs:  torch.Tensor,   # [B, 3]
    ) -> torch.Tensor:                # [B, 1, out_dim]

        B = voxel_feats.size(0)

        # ── 1. Find nearest voxel ──────────────────────────────────────
        diff    = voxel_locs - target_locs.unsqueeze(1)          # [B, N, 3]
        dist_sq = (diff ** 2).sum(dim=-1)                        # [B, N]
        nearest = dist_sq.argmin(dim=-1)                         # [B]

        nearest_feat = voxel_feats[
            torch.arange(B, device=voxel_feats.device), nearest
        ]                                                        # [B, feat_dim]

        # ── 2. Project voxel feat ──────────────────────────────────────
        vox = self.feat_norm(self.feat_proj(nearest_feat))       # [B, query_dim]

        # ── 3. Encode location → FiLM params ──────────────────────────
        loc_cond        = self.loc_encoder(target_locs / 1000.0) # [B, query_dim]
        scale, shift    = self.film(loc_cond).chunk(2, dim=-1)   # [B, query_dim] each
        # scale: sigmoid so it's in (0,1) — multiplicative selection
        # shift: unbounded — can suppress or amplify any dimension
        scale = scale.sigmoid()

        # ── 4. FiLM modulation ─────────────────────────────────────────
        extracted = vox * scale + shift                          # [B, query_dim]

        # ── 5. Project to LLM space ────────────────────────────────────
        return self.output_proj(extracted).unsqueeze(1)          # [B, 1, out_dim] 

class LocationTokenExtractor_Stupid(nn.Module):
    def __init__(self, feat_dim: int, out_dim: int = None, query_dim: int = 512):
        super().__init__()
        out_dim = out_dim or feat_dim
        # LocationTokenExtractor — reduce intermediate dim
        '''
        self.extractor = nn.Sequential(
            nn.LayerNorm(feat_dim + 3),
            nn.Linear(feat_dim + 3, query_dim),   # query_dim=256, not lm_hidden
            nn.GELU(),
            nn.Linear(query_dim, out_dim),        # back to lm_hidden only at the end
            nn.LayerNorm(out_dim),
        )
        '''
        '''
        self.extractor = nn.Sequential(
            nn.LayerNorm(feat_dim + 3),
            nn.Linear(feat_dim + 3, query_dim),
            nn.GELU(),
            nn.Linear(query_dim, query_dim),
            nn.GELU(),
            nn.Linear(query_dim, out_dim),
            nn.LayerNorm(out_dim),
        )
        '''
        self.extractor = nn.Sequential(
            nn.LayerNorm(feat_dim + 3),
            nn.Linear(feat_dim + 3, query_dim * 2),
            nn.GELU(),
            nn.Linear(query_dim * 2, query_dim * 2),
            nn.GELU(),
            nn.Linear(query_dim * 2, query_dim),
            nn.GELU(),
            nn.Linear(query_dim, out_dim),
            nn.LayerNorm(out_dim),
        )
        
    def forward(
        self,
        voxel_feats: torch.Tensor,   # [B, N, feat_dim]
        voxel_locs:  torch.Tensor,   # [B, N, 3]
        target_locs: torch.Tensor,   # [B, 3]  (already filtered to has_loc samples)
    ) -> torch.Tensor:               # [B, 1, out_dim]

        # Find nearest voxel to target location for each sample
        diff    = voxel_locs - target_locs.unsqueeze(1)               # [B, N, 3]
        dist_sq = (diff ** 2).sum(dim=-1)                             # [B, N]
        nearest = dist_sq.argmin(dim=-1)                              # [B]

        # Gather nearest voxel feature
        nearest_feat = voxel_feats[
            torch.arange(voxel_feats.size(0), device=voxel_feats.device),
            nearest
        ]                                                             # [B, feat_dim]

        # Normalize location to [0,1] and concatenate with feature
        target_locs_n = target_locs / 1000.0                         # [B, 3]
        fused = torch.cat([nearest_feat, target_locs_n], dim=-1)     # [B, feat_dim+3]

        return self.extractor(fused).unsqueeze(1)                     # [B, 1, out_dim]
    
import logging
logging.getLogger("transformers.processing_utils").setLevel(logging.ERROR)
# ─────────────────────────────────────────────────────────────────────────────
# 1. Query Compressor + Cross-Attention Refiner
# ─────────────────────────────────────────────────────────────────────────────
class PromptGuidedFeatureRefinement(nn.Module):
    def __init__(self, text_dim, feat_dim, query_dim=288, num_heads=6, 
                 num_layers=2, dropout=0.0, spatialattn=True, pretrain=False):
        super().__init__()

        # Prompt self-refinement
        self.prompt_proj = nn.Linear(text_dim, query_dim, bias=False)
        self.prompt_self_attn_layers = nn.ModuleList([
            _SelfAttnBlock(query_dim, num_heads, dropout) for _ in range(num_layers)
        ])
        self.prompt_norm = nn.LayerNorm(query_dim)

        # Semantic pathway — each voxel cross-attends over refined prompt
        if not pretrain:
            self.vis_proj = nn.Linear(feat_dim, query_dim, bias=False)
            self.spatialattn = spatialattn
            if self.spatialattn:
                self.semantic_xattn_layers = nn.ModuleList([
                    SpatiallyAwareXAttnBlock(query_dim, query_dim, num_heads, dropout) for _ in range(num_layers)
                ])
            else:
                self.semantic_xattn_layers = nn.ModuleList([
                    _XAttnBlock(query_dim, query_dim, num_heads, dropout) for _ in range(num_layers)
                ])
            self.vis_norm = nn.LayerNorm(query_dim)
            self.semantic_out_proj = nn.Linear(query_dim, feat_dim, bias=False)
            nn.init.zeros_(self.semantic_out_proj.weight)  # stable init

        self.norm_out = nn.LayerNorm(feat_dim)

    def refine_prompt(
        self,
        prompt_embeddings: torch.Tensor,     # [B, L, text_dim]
        prompt_mask: Optional[torch.Tensor], # [B, L]
    ) -> torch.Tensor:                       # [B, L, query_dim]
        x = self.prompt_proj(prompt_embeddings)
        for layer in self.prompt_self_attn_layers:
            x = layer(x, mask=prompt_mask)
        return self.prompt_norm(x)

    def refine_visual(
        self,
        visual_features: torch.Tensor,              # [B, N, feat_dim]
        prompt_refined:  torch.Tensor,              # [B, L, query_dim]
        voxel_locs:      torch.Tensor,
        prompt_mask:     Optional[torch.Tensor] = None,
    ) -> torch.Tensor:                              # [B, N, feat_dim]

        # Each voxel attends over refined prompt → additive delta
        x = self.vis_proj(visual_features)
        if self.spatialattn:
            for layer in self.semantic_xattn_layers:
                x = layer(x, prompt_refined, context_mask=prompt_mask, voxel_locs=voxel_locs)
        else:
            for layer in self.semantic_xattn_layers:
                x = layer(x, prompt_refined, context_mask=prompt_mask)
        
        x = self.vis_norm(x)
        delta = self.semantic_out_proj(x)           # [B, N, feat_dim], zero at init

        return self.norm_out(visual_features + delta)
  
  
   
class _SelfAttnBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, dropout: float = 0.0):
        super().__init__()
        self.norm    = nn.LayerNorm(dim)
        self.attn    = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.norm_ffn = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 4, bias=False),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 4, dim, bias=False),
        )

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # key_padding_mask expects True = ignore, so invert the attention mask
        kpm = ~mask if mask is not None else None
        normed = self.norm(x)
        out, _ = self.attn(normed, normed, normed, key_padding_mask=kpm)
        x = x + out
        x = x + self.ffn(self.norm_ffn(x))
        return x
    
    
class _XAttnBlock(nn.Module):
    """
    Single cross-attention + FFN block.
    queries attend over context; query state is updated.
    """
 
    def __init__(
        self,
        query_dim:        int,
        context_dim:      int,
        num_heads:        int,
        dropout:          float = 0.0,
        context_proj_dim: Optional[int] = None,  # if None, use query_dim
    ):
        super().__init__()
        kv_dim = context_proj_dim or query_dim
        assert query_dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim  = query_dim // num_heads
        self.scale     = self.head_dim ** -0.5
 
        self.norm_q   = nn.LayerNorm(query_dim)
        self.norm_ctx = nn.LayerNorm(context_dim)
 
        self.q_proj   = nn.Linear(query_dim,  query_dim, bias=False)
        self.k_proj   = nn.Linear(context_dim, kv_dim,   bias=False)
        self.v_proj   = nn.Linear(context_dim, kv_dim,   bias=False)
        self.out_proj = nn.Linear(kv_dim,      query_dim, bias=False)
        self.drop     = nn.Dropout(dropout)
 
        self.norm_ffn = nn.LayerNorm(query_dim)
        self.ffn = nn.Sequential(
            nn.Linear(query_dim, query_dim * 4, bias=False),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(query_dim * 4, query_dim, bias=False),
        )
 
    def _split(self, x: torch.Tensor) -> torch.Tensor:
        B, S, D = x.shape
        return x.view(B, S, self.num_heads, self.head_dim).transpose(1, 2)
 
    def _merge(self, x: torch.Tensor) -> torch.Tensor:
        return x.transpose(1, 2).reshape(x.size(0), x.size(2), -1)
 
    def forward(
        self,
        queries: torch.Tensor,
        context: torch.Tensor,
        context_mask: Optional[torch.Tensor] = None,
        voxel_locs:  Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        residual = queries
        Q  = self._split(self.q_proj(self.norm_q(queries)))
        K_ = self._split(self.k_proj(self.norm_ctx(context)))
        V  = self._split(self.v_proj(self.norm_ctx(context)))
 
        attn_bias = None
        if context_mask is not None:
            # [B, L] → [B, 1, 1, L] additive mask
            attn_bias = (1.0 - context_mask.float())[:, None, None, :] * -1e4
 
        out = F.scaled_dot_product_attention(
            Q, K_, V, attn_mask=attn_bias,
            dropout_p=self.drop.p if self.training else 0.0,
        )
        queries = residual + self.out_proj(self._merge(out))
        queries = queries  + self.ffn(self.norm_ffn(queries))
        return queries

def param_checksum(model):
    return sum(p.sum().item() for p in model.parameters())


class SceneContextExtractor(nn.Module):
    """
    Extracts K compressed scene-level tokens from N voxel features
    via cross-attention with learnable queries.
    
    The queries learn to summarize different aspects of the scene
    (e.g. one query for layout, one for object types, etc.)
    regardless of the prompt — this is global context.
    """
    def __init__(
        self,
        feat_dim:    int,
        num_tokens:  int = 8,
        num_heads:   int = 8,
        num_layers:  int = 2,
        dropout:     float = 0.0,
    ):
        super().__init__()
        self.num_tokens = num_tokens

        # Learnable query tokens — one per compressed output token
        self.query_tokens = nn.Parameter(
            torch.randn(1, num_tokens, feat_dim) * 0.02
        )

        # Cross-attention: queries attend over voxel features
        self.xattn_layers = nn.ModuleList([
            _XAttnBlock(
                query_dim=feat_dim,
                context_dim=feat_dim,
                num_heads=num_heads,
                dropout=dropout,
            )
            for _ in range(num_layers)
        ])

        self.norm_out = nn.LayerNorm(feat_dim)

    def forward(
        self,
        scene_feats: torch.Tensor,              # [B, N, feat_dim]
        pad_mask:    Optional[torch.Tensor] = None,  # [B, N] True=real
    ) -> torch.Tensor:                          # [B, num_tokens, feat_dim]

        B = scene_feats.size(0)
        queries = self.query_tokens.expand(B, -1, -1)   # [B, K, feat_dim]

        # Build key padding mask from pad_mask
        # _XAttnBlock context_mask: 1=real 0=pad
        context_mask = pad_mask.float() if pad_mask is not None else None

        for layer in self.xattn_layers:
            queries = layer(queries, scene_feats, context_mask=context_mask)

        return self.norm_out(queries)           # [B, K, feat_dim]
 
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional
 


class VisualProjector(nn.Module):
    """
    Projects frozen voxel features into LLM space while building
    spatial context via self-attention with learned 3D positional embeddings.
    
    Pipeline:
    1. Linear lift: scene_feat_dim → hidden_dim
    2. Add learned positional embedding (MLP over xyz coords)
    3. N layers of self-attention
    4. Linear project: hidden_dim → lm_hidden
    """
    def __init__(
        self,
        in_dim:     int,
        out_dim:    int,
        hidden_dim: int = 512,
        num_layers: int = 4,
        num_heads:  int = 8,
        dropout:    float = 0.0,
        use_rope:   bool = False,
        pos_coord_norm: bool = False,
    ):
        super().__init__()
        assert hidden_dim % num_heads == 0

        self.hidden_dim = hidden_dim
        self.num_heads  = num_heads
        self.head_dim   = hidden_dim // num_heads
        self.use_rope   = use_rope
        # See vision3d.pos_coord_norm. voxel_locs arrive in the [0,1000] scene
        # frame; fed raw into pos_embed's nn.Linear(3, 1152) the positional term
        # comes out ~237x larger than input_proj(x) that it is added to, so at
        # init x = f + p is ~100% position and ~0% visual feature. Mapping to
        # [-1,1] first brings it to ~0.26x. Adds no parameters -> checkpoints
        # load across the flag; only the numerics change.
        self.pos_coord_norm = pos_coord_norm

        # ── 1. Input lift ──────────────────────────────────────────────────
        self.input_proj = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden_dim),
        )

        # ── 2. Learned positional embedding from xyz coords ────────────────
        self.pos_embed = nn.Sequential(
            nn.Linear(3, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        # ── 3. Spatially-aware self-attention layers ───────────────────────
        self.layers = nn.ModuleList([
            _SpatialSelfAttnBlock(hidden_dim, num_heads, dropout, use_rope=use_rope)
            for _ in range(num_layers)
        ])

        # ── 4. Output projection to LLM space ─────────────────────────────
        self.output_proj = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, out_dim),
            nn.LayerNorm(out_dim),
        )

    def forward(
        self,
        x:          torch.Tensor,                   # [B, N, in_dim]
        voxel_locs: torch.Tensor,                   # [B, N, 3]
        pad_mask:   Optional[torch.Tensor] = None,  # [B, N] True=real
    ) -> torch.Tensor:                              # [B, N, out_dim]

        x = self.input_proj(x)                # [B, N, hidden_dim]
        _locs = (voxel_locs / 500.0 - 1.0) if self.pos_coord_norm else voxel_locs
        x = x + self.pos_embed(_locs)        # [B, N, hidden_dim]

        for layer in self.layers:
            x = layer(x, pad_mask, voxel_locs)

        return self.output_proj(x)            # [B, N, out_dim]
    
class _SpatialSelfAttnBlock(nn.Module):
    """
    Multi-head self-attention block (pre-norm, with FFN).

    Position handling depends on ``use_rope``:
      * ``use_rope=False`` (default): no positions here; spatial info comes only
        from the single additive ``pos_embed(voxel_locs)`` in
        ``VisualProjector.forward``. This is the historical behaviour and what all
        existing checkpoints were trained with.
      * ``use_rope=True``: symmetric 3D RoPE is applied to BOTH Q and K, so
        attention scores encode the relative 3D position between voxel pairs.
        Changes the architecture -> only enable for a fresh (re)train.
    """
    def __init__(self, dim: int, num_heads: int, dropout: float = 0.0,
                 use_rope: bool = False):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim  = dim // num_heads
        self.scale     = self.head_dim ** -0.5
        self.use_rope  = use_rope
        if use_rope:
            assert self.head_dim % 6 == 0, \
                f"3D RoPE needs head_dim % 6 == 0, got {self.head_dim}"

        self.norm    = nn.LayerNorm(dim)
        self.q_proj  = nn.Linear(dim, dim, bias=False)
        self.k_proj  = nn.Linear(dim, dim, bias=False)
        self.v_proj  = nn.Linear(dim, dim, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)
        self.drop    = nn.Dropout(dropout)

        self.norm_ffn = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 4, bias=False),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 4, dim, bias=False),
        )

    def _split(self, x):
        B, N, D = x.shape
        return x.view(B, N, self.num_heads, self.head_dim).transpose(1, 2)

    def _merge(self, x):
        return x.transpose(1, 2).reshape(x.size(0), x.size(2), -1)

    def forward(
        self,
        x:          torch.Tensor,                     # [B, N, dim]
        pad_mask:   Optional[torch.Tensor] = None,    # [B, N] True=real
        voxel_locs: Optional[torch.Tensor] = None,    # [B, N, 3] in [0,1000]
    ) -> torch.Tensor:

        residual = x
        x_norm = self.norm(x)

        Q = self._split(self.q_proj(x_norm))   # [B, H, N, head_dim]
        K = self._split(self.k_proj(x_norm))   # [B, H, N, head_dim]
        V = self._split(self.v_proj(x_norm))   # [B, H, N, head_dim]

        # Optional symmetric 3D RoPE on Q and K (relative voxel position in the
        # dot product). Off by default -> position enters only via the additive
        # pos_embed applied once in VisualProjector.forward.
        if self.use_rope and voxel_locs is not None:
            freqs = build_3d_rope_freqs(voxel_locs, self.head_dim, device=x.device)
            Q = apply_3d_rope(Q, freqs)
            K = apply_3d_rope(K, freqs)

        # key_padding_mask for sdpa: True = ignore
        attn_mask = None
        if pad_mask is not None:
            # [B, 1, 1, N] additive mask
            attn_mask = (~pad_mask).float()[:, None, None, :] * -1e4

        out = F.scaled_dot_product_attention(
            Q, K, V,
            attn_mask=attn_mask,
            dropout_p=self.drop.p if self.training else 0.0,
        )
        x = residual + self.out_proj(self._merge(out))
        x = x + self.ffn(self.norm_ffn(x))
        return x
    
class SceneTokenCompressor(nn.Module):
    def __init__(self, feat_dim, num_tokens=192, qk_dim=256, num_heads=8, num_layers=2, dropout=0.0):
        super().__init__()
        self.num_tokens = num_tokens
        self.num_heads  = num_heads
        self.qk_dim     = qk_dim
        self.feat_dim   = feat_dim
        assert qk_dim % num_heads == 0
        assert feat_dim % num_heads == 0

        # Queries in qk_dim space — cheap
        self.query_tokens = nn.Parameter(
            torch.randn(1, num_tokens, qk_dim) * 0.02
        )

        # Per-layer projections
        # Q, K in qk_dim — cheap attention weights
        # V in feat_dim — full information readout
        self.q_projs  = nn.ModuleList([nn.Linear(qk_dim,  qk_dim,   bias=False) for _ in range(num_layers)])
        self.k_projs  = nn.ModuleList([nn.Linear(feat_dim, qk_dim,  bias=False) for _ in range(num_layers)])
        self.v_projs  = nn.ModuleList([nn.Linear(feat_dim, feat_dim, bias=False) for _ in range(num_layers)])
        self.out_projs = nn.ModuleList([nn.Linear(feat_dim, qk_dim,  bias=False) for _ in range(num_layers)])

        self.norm_qs  = nn.ModuleList([nn.LayerNorm(qk_dim)   for _ in range(num_layers)])
        self.norm_ctxs = nn.ModuleList([nn.LayerNorm(feat_dim) for _ in range(num_layers)])

        self.head_dim_qk = qk_dim  // num_heads
        self.head_dim_v  = feat_dim // num_heads
        self.scale       = self.head_dim_qk ** -0.5

        self.norm_out  = nn.LayerNorm(qk_dim)

        # Final projection to feat_dim
        self.output_proj = nn.Sequential(
            nn.Linear(qk_dim, feat_dim),
            nn.LayerNorm(feat_dim),
        )
        nn.init.zeros_(self.output_proj[0].weight)

    def forward(
        self,
        scene_refined: torch.Tensor,              # [B, N, feat_dim]
        pad_mask:      Optional[torch.Tensor] = None,  # [B, N]
    ) -> torch.Tensor:                            # [B, num_tokens, feat_dim]

        B, N, _ = scene_refined.shape
        M = self.num_tokens
        H = self.num_heads

        queries = self.query_tokens.expand(B, -1, -1)   # [B, M, qk_dim]

        attn_bias = None
        if pad_mask is not None:
            attn_bias = (1.0 - pad_mask.float())[:, None, None, :] * -1e4

        for i in range(len(self.q_projs)):
            # Q: [B, M, qk_dim] → [B, H, M, qk_head_dim]
            Q = self.q_projs[i](self.norm_qs[i](queries))
            Q = Q.view(B, M, H, self.head_dim_qk).transpose(1, 2)

            ctx = self.norm_ctxs[i](scene_refined)

            # K: [B, N, qk_dim] → [B, H, N, qk_head_dim]  cheap
            K = self.k_projs[i](ctx)
            K = K.view(B, N, H, self.head_dim_qk).transpose(1, 2)

            # V: [B, N, feat_dim] → [B, H, N, v_head_dim]  full dim
            V = self.v_projs[i](ctx)
            V = V.view(B, N, H, self.head_dim_v).transpose(1, 2)

            # Attention weights from cheap Q/K, applied to full-dim V
            attn = (Q @ K.transpose(-2, -1)) * self.scale   # [B, H, M, N]
            if attn_bias is not None:
                attn = attn + attn_bias
            attn = attn.softmax(dim=-1)

            # Read out full-dim values
            out = (attn @ V)                                 # [B, H, M, v_head_dim]
            out = out.transpose(1, 2).reshape(B, M, -1)      # [B, M, feat_dim]

            # Project back to qk_dim for next layer's queries
            queries = queries + self.out_projs[i](out)       # [B, M, qk_dim]

        queries = self.norm_out(queries)
        return self.output_proj(queries)                     # [B, M, feat_dim]
    
class GSAgent(nn.Module):

    def __init__(self, cfg):
        super().__init__()
        config_path = cfg.llm.cfg_path
        if getattr(cfg.vision3d, 'qwen35', False):
            model_name_or_path = config_path
            self.qwen_3d = Qwen3_5ForCausalLM.from_pretrained(model_name_or_path)
            self.processor = AutoProcessor.from_pretrained(model_name_or_path)
            lm_hidden = self.qwen_3d.base_model.config.hidden_size
            self.lm = self.qwen_3d.base_model
            self.vis_pad_token = "<|quad_start|>"
            self.vis_pad_token_id = 248051
            self.loc_token_id = 248049
        else:
            model_name_or_path = config_path   # llm.cfg_path, e.g. Qwen3-VL-4B-Instruct/
            self.qwen_3d = Qwen3VLForConditionalGeneration.from_pretrained(model_name_or_path)
            self.processor = AutoProcessor.from_pretrained(config_path)
            lm_hidden = self.qwen_3d.base_model.language_model.config.hidden_size
            self.lm = self.qwen_3d.base_model.language_model
            self.vis_pad_token = "<|quad_start|>"
            self.vis_pad_token_id = 151650
            self.loc_token_id = 151651
            self.ctx_pad_token="<|video_pad|>"
            self.ctx_pad_token_id=151656

        self.qwen_3d.to("cuda")
        self.pad_token_id = self.processor.tokenizer.pad_token_id

        assistant_header = "<|im_start|>assistant\n"
        self.header_ids = self.processor.tokenizer.encode(assistant_header, add_special_tokens=False)
        config = AutoConfig.from_pretrained(config_path)

        logger.info(f"Build {cfg.llm.name} from {cfg.llm.cfg_path}")
        self.max_context_len = cfg.llm.max_context_len
        self.max_out_len = cfg.llm.max_out_len
        self.num_vis_tokens = cfg.vision3d.num_vis_tokens
        self.num_region_tokens = cfg.vision3d.num_region_tokens
        self.concat_layers = cfg.vision3d.concat_layers
        self.regions_tokens_separate = cfg.vision3d.regions_tokens_separate
        self.deepstack = cfg.vision3d.get("deepstack", False)
        self.no_vis = cfg.vision3d.no_vis
        self.qwenllm = cfg.vision3d.get("qwenllm", False)
        self.concat_pos = cfg.vision3d.concat_pos
        self.concat_layers = cfg.vision3d.concat_layers
        self.attn_filtering = cfg.vision3d.attn_filtering
        self.infonce_coeff = cfg.vision3d.infonce_coeff
        self.pool_on_coords = cfg.vision3d.pool_on_coords
        self.scene_feat_dim = getattr(cfg.vision3d, 'scene_feat_dim', 1024)
        self.spatialattn = getattr(cfg.vision3d, 'spatialattn', True)
        self.pretrain = getattr(cfg.vision3d, 'pretrain', False)
        self.scene_overview = getattr(cfg.vision3d, 'scene_overview', True)
        # Opt-in flags (default OFF to preserve existing-checkpoint behaviour;
        # enable for a fresh retrain):
        #   projector_rope        -> symmetric 3D RoPE in VisualProjector self-attn
        #   scene_downsample_sorted -> topk(sorted=True) in _downsample_scene_tokens
        self.projector_rope = getattr(cfg.vision3d, 'projector_rope', False)
        #   pos_coord_norm -> [0,1000] coords mapped to [-1,1] before BOTH positional
        #                     MLPs (this projector's pos_embed and the pcd_encoder's
        #                     voxel3DPositionalEncoding_layer). Default OFF so
        #                     in-flight runs and existing recipes are untouched.
        self.pos_coord_norm = getattr(cfg.vision3d, 'pos_coord_norm', False)
        self.scene_downsample_sorted = getattr(cfg.vision3d, 'scene_downsample_sorted', False)

        if not self.no_vis:
            self.pcd_encoder = build_module(cfg.vision3d)

        # NOTE on scaling when changing rank: plain LoRA scales the update by
        # lora_alpha / r, so raising r while holding alpha HALVES the effective
        # update (r=16,alpha=32 -> 2.0; r=32,alpha=32 -> 1.0). Move alpha with r
        # to hold the scale. use_rslora instead scales by alpha / sqrt(r), which
        # keeps training stable as r grows but is a DIFFERENT scaling law — do not
        # flip it in the same experiment that changes r, or the two confound.
        lora_config = LoraConfig(
            r=cfg.llm.lora.rank,
            lora_alpha=cfg.llm.lora.alpha,
            target_modules=cfg.llm.lora.target_modules,
            lora_dropout=cfg.llm.lora.dropout,
            use_rslora=bool(cfg.llm.lora.get('use_rslora', False)),
            bias='none',
            task_type="CAUSAL_LM",
            modules_to_save=[]
        )
        self.qwen_3d = get_peft_model(self.qwen_3d, peft_config=lora_config)
        self.qwen_3d.print_trainable_parameters()

        self.loc_align_needed = cfg.vision3d.get("infonce_needed", False)

        # ── Visual projector — replaces deepstack_merger_list + projector ──
        # Pads first, then projects with spatial self-attention + 3D RoPE

        # NOTE: hidden_dim must be divisible by 6 for 3D RoPE (2 per axis × 3 axes)
        # 504 = 6 × 84, 8 heads → head_dim = 63 ✗
        # 528 = 6 × 88, 8 heads → head_dim = 66 ✗  
        # Best options: hidden_dim=384 (6×64, 6 heads, head_dim=64) ✓
        #            or hidden_dim=768 (6×128, 6 heads, head_dim=128) ✓
        # Using 384 to keep param count reasonable:
        self.visual_projector = VisualProjector(
            in_dim=self.scene_feat_dim,
            out_dim=lm_hidden,
            hidden_dim=1152,
            num_layers=4,
            num_heads=4,
            dropout=0.1,
            use_rope=self.projector_rope,
            pos_coord_norm=self.pos_coord_norm,
        )
        
        if self.scene_overview:
            self.scene_context_extractor = SceneContextExtractor(
                feat_dim=lm_hidden,
                num_tokens=8,
                num_heads=8,
                num_layers=2,
                dropout=0.0,
            )
            self.num_context_tokens = 8
        else:
            self.scene_context_extractor = None
            self.num_context_tokens = 0

        self.prompt_feature_refiner = PromptGuidedFeatureRefinement(
            text_dim=lm_hidden,
            feat_dim=lm_hidden,
            query_dim=288 if self.spatialattn else 256,
            num_heads=6 if self.spatialattn else 8,
            num_layers=2,
            dropout=0.0,
            spatialattn=self.spatialattn,
            pretrain=self.pretrain,
        )

        if self.num_vis_tokens == "stupid":
            self.location_token_extractor = LocationTokenExtractor_Stupid(
                feat_dim=self.scene_feat_dim,
                out_dim=lm_hidden,
            )
        elif self.num_vis_tokens == "film":
            self.location_token_extractor = LocationTokenExtractorFilm(
                feat_dim=self.scene_feat_dim,
                out_dim=lm_hidden,
                query_dim=1024,
            )
        else:
            self.location_token_extractor = LocationTokenExtractor(
                feat_dim=self.scene_feat_dim,
                out_dim=lm_hidden,
            )
            
        self.task_vis_tokens=128
        '''
        self.scene_token_compressor = SceneTokenCompressor(
            feat_dim=lm_hidden,
            num_tokens=128,
            qk_dim=lm_hidden,      # all attention ops in 256-dim space
            num_heads=4,
            num_layers=2,
            dropout=0.0,
        )
        '''

    def forward_3d(
        self,
        scene_input,
        regions_expected,
        prompt_embeddings: torch.Tensor,
        prompt_mask: Optional[torch.Tensor],
    ):
        # ── 1. Encode 3D scene ─────────────────────────────────────────────
        data_dict_instance, pcd_logs, _, _ = \
            self.pcd_encoder(scene_input, regions_expected=None, interleave=False,
                            infonce_needed=False)

        scene_feats_final, batch_ids_final, coords_1000 = data_dict_instance["scene_tokens"]
        '''
        # ── 2. Early spatial downsampling 27k → ~512 ──────────────────────
        # Must happen before VisualProjector — 27k tokens makes self-attention
        # infeasible (O(n²) = O(729M) per scene)
        scene_feats_final, coords_1000, batch_ids_final = self._spatial_downsample(
            scene_feats_final,
            coords_1000,
            batch_ids_final,
            target_n=2048,
        )
        '''
        # ── 3. Pad into dense batch tensor ────────────────────────────────
        B      = prompt_embeddings.size(0)
        counts = torch.bincount(batch_ids_final, minlength=B)
        max_n  = counts.max().item()   # now ~512, not 27k
        device = scene_feats_final.device
        dtype  = scene_feats_final.dtype
        scene_raw_padded = torch.zeros(B, max_n, self.scene_feat_dim, device=device, dtype=dtype)
        coord_padded     = torch.zeros(B, max_n, 3, device=device, dtype=dtype)
        pad_mask         = torch.zeros(B, max_n, device=device, dtype=torch.bool)
        ptr = 0
        for b in range(B):
            n = counts[b].item()
            scene_raw_padded[b, :n] = scene_feats_final[ptr:ptr + n]
            coord_padded[b, :n]     = coords_1000[ptr:ptr + n]
            pad_mask[b, :n]         = True
            ptr += n

        

        # ── 5. Location token ──────────────────────────────────────────────
        NO_LOC   = -100.0
        obj_locs = scene_input["obj_locs"]
        has_loc  = (obj_locs[:, 0] != NO_LOC)
        loc_tokens = None
        if has_loc.any():
            safe_locs = obj_locs.clone().masked_fill(~has_loc.unsqueeze(-1), 0.0)
            loc_tokens = self.location_token_extractor(
                scene_raw_padded, coord_padded, safe_locs
            )                                                         # [B, 1, lm_hidden]
            loc_tokens = loc_tokens * has_loc.float().view(B, 1, 1)

        # ── 6. Early return for pretrain ───────────────────────────────────
        if self.pretrain:
            return (
                None,    # [B, max_n, lm_hidden]
                None,        # [B, max_n]
                None,          # [B]
                None,    # [B, max_n, 3]
                None,   # [B, K, lm_hidden]
                loc_tokens,
                has_loc,
            )
            
         # ── 2. Early spatial downsampling 27k → ~512 ──────────────────────
        # Must happen before VisualProjector — 27k tokens makes self-attention
        # infeasible (O(n²) = O(729M) per scene)
        scene_feats_final, coords_1000, batch_ids_final = self._spatial_downsample(
            scene_feats_final,
            coords_1000,
            batch_ids_final,
            target_n=2048,
        )
        # ── 3. Pad into dense batch tensor ────────────────────────────────
        B      = prompt_embeddings.size(0)
        counts = torch.bincount(batch_ids_final, minlength=B)
        max_n  = counts.max().item()   # now ~512, not 27k
        device = scene_feats_final.device
        dtype  = scene_feats_final.dtype
        scene_raw_padded = torch.zeros(B, max_n, self.scene_feat_dim, device=device, dtype=dtype)
        coord_padded     = torch.zeros(B, max_n, 3, device=device, dtype=dtype)
        pad_mask         = torch.zeros(B, max_n, device=device, dtype=torch.bool)
        ptr = 0
        for b in range(B):
            n = counts[b].item()
            scene_raw_padded[b, :n] = scene_feats_final[ptr:ptr + n]
            coord_padded[b, :n]     = coords_1000[ptr:ptr + n]
            pad_mask[b, :n]         = True
            ptr += n

        # ── 4. VisualProjector — now feasible at 512 tokens ───────────────
        scene_padded = self.visual_projector(
            scene_raw_padded, coord_padded, pad_mask
        )   # [B, ~512, lm_hidden]
    
        # ── 4. Extract global scene context tokens ─────────────────────────
        # These are prompt-independent — always K=8 tokens summarizing the scene
        # (skipped when scene_overview=False -> extractor is None; emit 0 tokens).
        if self.scene_context_extractor is not None:
            scene_context = self.scene_context_extractor(
                scene_padded, pad_mask
            )   # [B, K, lm_hidden]
        else:
            scene_context = scene_padded.new_zeros(
                scene_padded.size(0), 0, scene_padded.size(-1)
            )

        # ── 7. Refine prompt ───────────────────────────────────────────────
        prompt_refined = self.prompt_feature_refiner.refine_prompt(
            prompt_embeddings, prompt_mask
        )
        


        # ── 8. Semantic refinement — prompt-guided scene tokens ────────────
        scene_refined_padded = self.prompt_feature_refiner.refine_visual(
            visual_features=scene_padded,
            voxel_locs=coord_padded,
            prompt_refined=prompt_refined,
            prompt_mask=prompt_mask,
        )   # [B, max_n, lm_hidden]
        # ── 8. Downsample to max 192 tokens per scene ──────────────────────
        
        scene_refined_padded, counts = self._downsample_scene_tokens(
            scene_refined_padded=scene_refined_padded,
            scene_padded=scene_padded,
            pad_mask=pad_mask,
            counts=counts,
            max_tokens=192,
        )
        
        # ── 9. Unpad to flat [total_tokens, lm_hidden] ────────────────────
        scene_feats_refined = torch.cat(
            [scene_refined_padded[b, :counts[b].item()] for b in range(B)], dim=0
        )  # [total_tokens, lm_hidden]
        '''
        scene_compressed = self.scene_token_compressor(
            scene_refined_padded,
            pad_mask,
        ) 
        
        counts = torch.full((B,), self.task_vis_tokens, dtype=torch.long, device=device)

        # Unpad to flat — now always exactly B*192 tokens
        scene_feats_refined = scene_compressed.reshape(B * self.task_vis_tokens, -1)
        '''
        return (
            scene_feats_refined,   # [total_tokens, lm_hidden]    — prompt-guided tokens
            scene_context,         # [B, K, lm_hidden]            — global context tokens
            counts,                # [B]
            pcd_logs,
            coord_padded,          # [B, max_n, 3]
            loc_tokens,            # [B, 1, lm_hidden] or None
            has_loc,               # [B] bool
        )
    
    
    
    @property
    def device(self):
        return list(self.parameters())[0].device

    def count_params(self, parameters):
        tot = sum([math.prod(p.shape) for p in parameters])
        return tot

    def show_params_size(self, tot):
        if tot >= 1e9:
            return '{:.1f}B'.format(tot / 1e9)
        elif tot >= 1e6:
            return '{:.1f}M'.format(tot / 1e6)
        else:
            return '{:.1f}k'.format(tot / 1e3)

    def get_learnable_named_params(self):
        learnable_named_params = {}
        frozen_named_params = {}
        for n, p in self.named_parameters():
            if p.requires_grad:
                learnable_named_params.update({n: p})
            else:
                frozen_named_params.update({n: p})
        learnable_params_size = self.count_params(learnable_named_params.values())
        frozen_params_size = self.count_params(frozen_named_params.values())
        logger.info(
            f"Build LEO with {self.show_params_size(learnable_params_size + frozen_params_size)} parameters, "
            + f"{self.show_params_size(learnable_params_size)} learnable and "
            + f"{self.show_params_size(frozen_params_size)} frozen"
        )
        logger.info(f"🧊 Frozen parameters: {list(frozen_named_params.keys())}")
        logger.info(f"🔥 Tuned parameters: {list(learnable_named_params.keys())}")
        return learnable_named_params

    def _get_prompt_embeddings(self, prompts, device):
        enc = self.processor.tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_context_len,
        ).to(device)
        embed_fn = self.lm.embed_tokens
        with torch.no_grad():
            prompt_embeds = embed_fn(enc["input_ids"])
        prompt_mask = enc["attention_mask"].bool()
        return prompt_embeds, prompt_mask

    def _build_prompt_string(
        self,
        n_scene_tokens: int,
        text_prompt:    str,
        has_loc:        bool,
    ) -> str:
        """
        Builds the raw prompt string with special tokens.
        
        Structure:
        <|vision_start|>[K video_pad = global context]<|vision_end|>
        <|vision_start|>[N image_pad = prompt-guided scene]<|vision_end|>
        [text prompt]
        [loc placeholder if has_loc]
        """
        K   = self.num_context_tokens
        ctx = self.ctx_pad_token * K                     # K global context placeholders
        sc  = self.vis_pad_token * n_scene_tokens         # N scene token placeholders
        loc = self.vis_pad_token if has_loc else ""       # reuse vis_pad for loc injection
        # Note: loc uses a separate token id (self.loc_token_id) set in __init__
        # so injection is by token_id not position — use the dedicated loc token string
        loc_str = "<|quad_end|>" if has_loc else ""       # loc_token_id = 151651

        return (
            f"<|vision_start|>{ctx}<|vision_end|>"
            f"<|vision_start|>{sc}<|vision_end|>"
            f"{text_prompt}{loc_str}"
        )


    def _build_full_input_embeds(
        self,
        inputs,
        image_embeds,        # [total_scene_tokens, lm_hidden] — prompt-guided
        scene_context,       # [B, K, lm_hidden] — global context
        vis_feats_counts,    # [B]
        device,
        loc_tokens,          # [B, 1, lm_hidden] or None
    ):
        input_ids   = inputs["input_ids"]                          # [B, seq_len]
        embed_fn    = self.lm.embed_tokens
        full_embeds = embed_fn(input_ids).clone()                  # [B, seq_len, lm_hidden]

        scene_ptr = 0
        for b in range(input_ids.size(0)):
            ids = input_ids[b]

            if not self.pretrain:
                # ── Global context tokens — video_pad positions ────────────────
                ctx_positions = (ids == self.ctx_pad_token_id).nonzero(as_tuple=True)[0]
                K = self.num_context_tokens
                assert len(ctx_positions) == K, (
                    f"Sample {b}: expected {K} ctx tokens, found {len(ctx_positions)}"
                )
                full_embeds[b, ctx_positions] = scene_context[b].to(full_embeds.dtype)

                # ── Prompt-guided scene tokens — image_pad positions ───────────
                vis_positions = (ids == self.vis_pad_token_id).nonzero(as_tuple=True)[0]
                n_vis = vis_feats_counts[b].item()
                assert len(vis_positions) == n_vis, (
                    f"Sample {b}: expected {n_vis} scene tokens, found {len(vis_positions)}"
                )
                full_embeds[b, vis_positions] = \
                    image_embeds[scene_ptr:scene_ptr + n_vis].to(full_embeds.dtype)
                scene_ptr += n_vis

            # ── Location token — loc_token_id position ─────────────────────
            if loc_tokens is not None:
                loc_positions = (ids == self.loc_token_id).nonzero(as_tuple=True)[0]
                if len(loc_positions) > 0:
                    full_embeds[b, loc_positions[0]] = \
                        loc_tokens[b, 0].to(full_embeds.dtype)

        return full_embeds, inputs["attention_mask"]

    def _mask_labels(self, inputs, device):
        input_ids = inputs["input_ids"].clone()
        labels = input_ids.clone()
        labels[labels == self.processor.tokenizer.pad_token_id] = -100

        header_len = len(self.header_ids)
        for b in range(input_ids.size(0)):
            ids = input_ids[b].tolist()
            found = False
            for i in range(len(ids) - header_len + 1):
                if ids[i:i + header_len] == self.header_ids:
                    labels[b, :i + header_len] = -100
                    found = True
                    break
            if not found:
                labels[b, :] = -100

        return labels

    def _compute_loc_alignment_loss(
        self,
        loc_tokens: torch.Tensor,    # [B, 1, lm_hidden]
        has_loc:    torch.Tensor,    # [B] bool
        llm_output: torch.Tensor,    # [B, seq_len, lm_hidden]
        labels:     torch.Tensor,    # [B, seq_len]
        input_ids:  torch.Tensor,    # [B, seq_len] — to find class token positions
    ) -> torch.Tensor:

        if not has_loc.any():
            return torch.tensor(0.0, device=loc_tokens.device, dtype=loc_tokens.dtype)

        # Find the comma token id — class ends at the first comma in the output
        comma_id = self.processor.tokenizer.encode(",", add_special_tokens=False)[0]

        class_pool = []
        for b in range(loc_tokens.size(0)):
            if not has_loc[b]:
                class_pool.append(torch.zeros(
                    llm_output.size(-1), device=llm_output.device, dtype=llm_output.dtype
                ))
                continue

            # Output positions are where labels != -100
            out_positions = (labels[b] != -100).nonzero(as_tuple=True)[0]  # [T]

            if len(out_positions) == 0:
                class_pool.append(torch.zeros(
                    llm_output.size(-1), device=llm_output.device, dtype=llm_output.dtype
                ))
                continue

            # Find first comma among output tokens — class tokens are before it
            out_ids = input_ids[b, out_positions]                          # [T]
            comma_positions = (out_ids == comma_id).nonzero(as_tuple=True)[0]

            if len(comma_positions) == 0:
                # No comma found — use all output tokens as fallback
                class_positions = out_positions
            else:
                # Tokens strictly before the first comma
                first_comma = comma_positions[0].item()
                class_positions = out_positions[:first_comma]

            if len(class_positions) == 0:
                class_pool.append(torch.zeros(
                    llm_output.size(-1), device=llm_output.device, dtype=llm_output.dtype
                ))
                continue

            # Mean pool hidden states at class token positions
            class_pool.append(llm_output[b, class_positions].mean(0))     # [lm_hidden]

        class_emb = torch.stack(class_pool, dim=0)                        # [B, lm_hidden]

        # Project location token, stop grad on LLM side
        loc_emb = loc_tokens.squeeze(1)   # [B, lm_hidden] — already in LLM space
        out_emb = class_emb.detach()      # [B, lm_hidden] — LLM hidden states

        cos_sim = F.cosine_similarity(loc_emb, out_emb, dim=-1)           # [B]
        loss = (1 - cos_sim) * has_loc.float()
        return loss.sum() / has_loc.float().sum().clamp(min=1)


    def _downsample_scene_tokens(
        self,
        scene_refined_padded: torch.Tensor,   # [B, max_n, lm_hidden]
        scene_padded:         torch.Tensor,   # [B, max_n, lm_hidden] — pre-refinement
        pad_mask:             torch.Tensor,   # [B, max_n] bool
        counts:               torch.Tensor,   # [B]
        max_tokens:           int = 192,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Keeps up to max_tokens tokens per scene, selected by delta magnitude
        (how much the refinement changed each token — higher = more relevant to prompt).
        
        Returns:
            downsampled : [B, max_tokens, lm_hidden]
            new_counts  : [B]
        """
        B, max_n, D = scene_refined_padded.shape
        device = scene_refined_padded.device

        # Delta magnitude — how much did refinement change each token
        delta_norm = (scene_refined_padded - scene_padded).norm(dim=-1)  # [B, max_n]

        # Mask out padding so they never get selected
        delta_norm = delta_norm.masked_fill(~pad_mask, -1.0)             # [B, max_n]

        # How many tokens to keep per sample
        new_counts = counts.clamp(max=max_tokens)                        # [B]
        global_max = new_counts.max().item()

        # Select top-k by delta magnitude
        # topk along dim=1 — for samples with fewer than max_tokens real tokens,
        # the padding positions (score=-1) will fill the tail which we mask out anyway
        # sorted=True guarantees the real tokens (score >= 0) come before any padding
        # (score = -1) in the returned order, so the caller's `[:new_counts[b]]` slice
        # can never pick up a padding token for scenes with < max_tokens valid tokens.
        # Default False reproduces existing checkpoints bit-for-bit; enable
        # `vision3d.scene_downsample_sorted=True` for a fresh retrain (correct).
        k = min(max_tokens, max_n)
        top_indices = delta_norm.topk(
            k, dim=1, sorted=self.scene_downsample_sorted).indices        # [B, k]

        # Gather selected tokens
        downsampled = scene_refined_padded.gather(
            1, top_indices.unsqueeze(-1).expand(-1, -1, D)
        )   # [B, k, D]

        # Trim to global_max to avoid passing unnecessary padding to the LLM
        downsampled = downsampled[:, :global_max, :]                     # [B, global_max, D]

        return downsampled, new_counts



    def _spatial_downsample(
        self,
        scene_feats:  torch.Tensor,   # [total, scene_feat_dim]
        coords_1000:  torch.Tensor,   # [total, 3]
        batch_ids:    torch.Tensor,   # [total]
        target_n:     int = 512,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Spatially pools 27k voxels down to ~target_n per scene using a voxel grid.
        Fast: single scatter_add, no learned params, no O(n²) ops.
        
        Returns:
            pooled_feats  : [total_pooled, scene_feat_dim]
            pooled_coords : [total_pooled, 3]
            pooled_bids   : [total_pooled]  batch ids
        """
        device = scene_feats.device
        B = batch_ids.max().item() + 1

        # Grid resolution: cbrt(target_n) cells per axis
        # target_n=512 → 8 cells/axis (8³=512)
        # target_n=1024 → 10 cells/axis (10³=1000)
        grid_res = int(round(target_n ** (1/3)))

        # Quantize coordinates to grid cells
        coords_n  = coords_1000 / 1000.0                               # [total, 3] in [0,1]
        cell_ids  = (coords_n * grid_res).long().clamp(0, grid_res - 1)# [total, 3]

        # Unique cell id per voxel (within its batch sample)
        flat_cell = (
            batch_ids * grid_res ** 3 +
            cell_ids[:, 0] * grid_res * grid_res +
            cell_ids[:, 1] * grid_res +
            cell_ids[:, 2]
        )                                                               # [total]

        # Sort by flat_cell for contiguous scatter
        order      = flat_cell.argsort()
        flat_cell  = flat_cell[order]
        scene_feats = scene_feats[order]
        coords_1000 = coords_1000[order]
        batch_ids   = batch_ids[order]

        # Find unique cells and inverse mapping
        unique_cells, inverse = torch.unique(flat_cell, return_inverse=True)
        n_cells = unique_cells.size(0)

        # Average-pool features into cells
        pooled_feats = torch.zeros(n_cells, scene_feats.size(1), device=device, dtype=scene_feats.dtype)
        pooled_feats.scatter_add_(0, inverse.unsqueeze(-1).expand(-1, scene_feats.size(1)), scene_feats)
        cell_counts  = torch.zeros(n_cells, device=device, dtype=torch.float32)
        cell_counts.scatter_add_(0, inverse, torch.ones(len(inverse), device=device))
        pooled_feats = pooled_feats / cell_counts.unsqueeze(-1).clamp(min=1)

        # Average-pool coordinates
        pooled_coords = torch.zeros(n_cells, 3, device=device, dtype=coords_1000.dtype)
        pooled_coords.scatter_add_(0, inverse.unsqueeze(-1).expand(-1, 3), coords_1000)
        pooled_coords = pooled_coords / cell_counts.unsqueeze(-1).clamp(min=1)

        # Batch ids per cell — take first occurrence (all same within a cell)
        pooled_bids = torch.zeros(n_cells, device=device, dtype=batch_ids.dtype)
        pooled_bids.scatter_(0, inverse, batch_ids)

        return pooled_feats, pooled_coords, pooled_bids

    def forward_pretrain(self, data_dict):
        device = self.device
        with torch.cuda.amp.autocast(dtype=torch.bfloat16):

            # ── I. 3D Vision ───────────────────────────────────────────────
            scene_input = {
                "coord":     data_dict["coord"],
                "feat":      data_dict["feat"],
                "obj_locs":  data_dict["obj_locs"],
                "grid_size": 0.01,
                "scene_id":  data_dict["scene_id"],
                "ds":        data_dict["ds"],
                "max_range": data_dict["max_range"],
                "min_range": data_dict["min_range"],
            }

            prompt_embeds, prompt_mask = self._get_prompt_embeddings(
                data_dict["prompt"], device
            )

            (_,
             _,
             _,
             _,
             _,
             loc_tokens,
             has_loc,
             ) = self.forward_3d(
                scene_input=scene_input,
                regions_expected=None,
                prompt_embeddings=prompt_embeds,
                prompt_mask=prompt_mask,
            )

            # ── II. Prepare LLM input ──────────────────────────────────────
            augmented_prompts = []
            for i, prompt in enumerate(data_dict["prompt"]):
                augmented_prompts.append(prompt + "<|object_ref_start|><|quad_end|><|object_ref_end|>"*has_loc[i])

            batch_messages = [
                [
                    {"role": "user",      "content": [{"type": "text", "text": augmented_prompts[i]}]},
                    {"role": "assistant", "content": [{"type": "text", "text": data_dict["output_gt"][i]}]},
                ]
                for i in range(len(augmented_prompts))
            ]

            inputs = self.processor.apply_chat_template(
                batch_messages,
                tokenize=True,
                add_generation_prompt=False,
                processor_kwargs={"padding": True, "padding_side": "right"},
                padding=True,
                padding_side="right",
                return_dict=True,
                enable_thinking=False,
                return_tensors="pt",
            ).to(device)

            full_embeds, attn_mask = self._build_full_input_embeds(
                inputs,
                None,
                None,
                {},
                device,
                (loc_tokens.to(dtype=prompt_embeds.dtype, device=device)
                 if loc_tokens is not None else None)
            )
            labels = self._mask_labels(inputs, device)

            # ── III. LLM forward ───────────────────────────────────────────
            self.loc_align_needed=False
            qwen_3d_out = self.qwen_3d(
                inputs_embeds=full_embeds,
                attention_mask=attn_mask,
                labels=labels,
                output_hidden_states=self.loc_align_needed,
            )

            # ── IV. Location alignment loss ────────────────────────────────
            loss_loc = torch.tensor(0.0, device=device, dtype=prompt_embeds.dtype)
            if self.loc_align_needed and loc_tokens is not None:
                # Last hidden state: [B, seq_len, lm_hidden]
                last_hidden = qwen_3d_out.hidden_states[-1]
                loss_loc = self._compute_loc_alignment_loss(
                    loc_tokens=loc_tokens.to(prompt_embeds.dtype),
                    has_loc=has_loc,
                    llm_output=last_hidden.to(prompt_embeds.dtype),
                    labels=labels,
                    input_ids=inputs["input_ids"],
                )
        data_dict["loss"]      = qwen_3d_out["loss"] #+  3*loss_loc
        data_dict["loss_nce"]  = loss_loc
        data_dict["loss_attn"] = torch.tensor(0.0, device=device)
        return data_dict
    
    
    @torch.no_grad()
    def generate_pretrain(
        self,
        data_dict,
        use_nucleus_sampling=False,
        num_beams=1,
        max_new_tokens=128,
        min_length=1,
        top_p=0.9,
        repetition_penalty=3.0,
        length_penalty=1.0,
        num_captions=1,
        temperature=1.0,
    ):
        device = self.device
        with torch.cuda.amp.autocast(dtype=torch.bfloat16):

            # ── I. 3D Vision ───────────────────────────────────────────────
            scene_input = {
                "coord":     data_dict["coord"],
                "feat":      data_dict["feat"],
                "obj_locs":  data_dict["obj_locs"],
                "grid_size": 0.01,
                "scene_id":  data_dict["scene_id"],
                "ds":        data_dict["ds"],
                "max_range": data_dict["max_range"],
                "min_range": data_dict["min_range"],
            }

            prompt_embeds, prompt_mask = self._get_prompt_embeddings(
                data_dict["prompt"], device
            )

            (_,
             _,
             _,
             _,
             _,
             loc_tokens,
             has_loc,
             ) = self.forward_3d(
                scene_input=scene_input,
                regions_expected=None,
                prompt_embeddings=prompt_embeds,
                prompt_mask=prompt_mask,
            )

            # ── II. Prepare LLM input ──────────────────────────────────────
            augmented_prompts = []
            for i, prompt in enumerate(data_dict["prompt"]):
                augmented_prompts.append(prompt + "<|object_ref_start|><|quad_end|><|object_ref_end|>"*has_loc[i])

            batch_messages = [
                [
                    {"role": "user",      "content": [{"type": "text", "text": augmented_prompts[i]}]},
                    {"role": "assistant", "content": [{"type": "text", "text": data_dict["output_gt"][i]}]},
                ]
                for i in range(len(augmented_prompts))
            ]

            inputs = self.processor.apply_chat_template(
                batch_messages,
                tokenize=True,
                add_generation_prompt=False,
                processor_kwargs={"padding": True, "padding_side": "right"},
                padding=True,
                padding_side="right",
                return_dict=True,
                enable_thinking=False,
                return_tensors="pt",
            ).to(device)

            full_embeds, attn_mask = self._build_full_input_embeds(
                inputs,
                None,
                None,
                {},
                device,
                (loc_tokens.to(dtype=prompt_embeds.dtype, device=device)
                 if loc_tokens is not None else None)
            )

            # ── III. LLM forward ───────────────────────────────────────────
            generated_ids = self.qwen_3d.generate(
                inputs_embeds=full_embeds,
                attention_mask=attn_mask,
                max_new_tokens=256,
                repetition_penalty=repetition_penalty,
                pad_token_id=self.pad_token_id,
                eos_token_id=self.processor.tokenizer.eos_token_id,
            )

        answers = self.processor.batch_decode(generated_ids, skip_special_tokens=False)
        answers = [a.replace("<|endoftext|>", "").replace("<|im_end|>", "") for a in answers]
        data_dict["output_txt"] = answers
        return data_dict


    def forward(self, data_dict):
        if self.pretrain:
            return self.forward_pretrain(data_dict=data_dict)
        device = self.device

        with torch.cuda.amp.autocast(dtype=torch.bfloat16):

            # ── I. 3D Vision ───────────────────────────────────────────────
            scene_input = {
                "coord":     data_dict["coord"],
                "feat":      data_dict["feat"],
                "obj_locs":  data_dict["obj_locs"],
                "grid_size": 0.01,
                "scene_id":  data_dict["scene_id"],
                "ds":        data_dict["ds"],
                "max_range": data_dict["max_range"],
                "min_range": data_dict["min_range"],
            }

            prompt_embeds, prompt_mask = self._get_prompt_embeddings(
                data_dict["prompt"], device
            )

            (image_embeds,
            scene_context,
            vis_feats_counts,
            _,
            _,
            loc_tokens,
            has_loc,
            ) = self.forward_3d(
                scene_input=scene_input,
                regions_expected=None,
                prompt_embeddings=prompt_embeds,
                prompt_mask=prompt_mask,
            )

            image_embeds  = image_embeds.to(dtype=prompt_embeds.dtype, device=device)
            scene_context = scene_context.to(dtype=prompt_embeds.dtype, device=device)

            # ── II. Build prompt strings ───────────────────────────────────
            augmented_prompts = []
            for i, prompt in enumerate(data_dict["prompt"]):
                n_vis = vis_feats_counts[i].item()
                hl    = has_loc[i].item()
                augmented_prompts.append(
                    self._build_prompt_string(n_vis, prompt, hl)
                )

            # ── III. Tokenize via chat template ────────────────────────────
            batch_messages = [
                [
                    {"role": "user",      "content": [{"type": "text", "text": augmented_prompts[i]}]},
                    {"role": "assistant", "content": [{"type": "text", "text": data_dict["output_gt"][i]}]},
                ]
                for i in range(len(augmented_prompts))
            ]

            inputs = self.processor.apply_chat_template(
                batch_messages,
                tokenize=True,
                add_generation_prompt=False,
                padding=True,
                padding_side="right",
                return_dict=True,
                enable_thinking=False,
                return_tensors="pt",
            ).to(device)

            # ── IV. Build embeddings + inject visual tokens ────────────────
            full_embeds, attn_mask = self._build_full_input_embeds(
                inputs,
                image_embeds,
                scene_context,
                vis_feats_counts,
                device,
                loc_tokens.to(dtype=prompt_embeds.dtype, device=device) \
                    if loc_tokens is not None else None,
            )

            labels = self._mask_labels(inputs, device)

            # ── V. LLM forward ─────────────────────────────────────────────
            self.loc_align_needed=False
            qwen_3d_out = self.qwen_3d(
                inputs_embeds=full_embeds,
                attention_mask=attn_mask,
                labels=labels,
                output_hidden_states=self.loc_align_needed,
            )

            loss_loc = torch.tensor(0.0, device=device, dtype=prompt_embeds.dtype)
            if self.loc_align_needed and loc_tokens is not None:
                last_hidden = qwen_3d_out.hidden_states[-1]
                loss_loc = self._compute_loc_alignment_loss(
                    loc_tokens=loc_tokens.to(prompt_embeds.dtype),
                    has_loc=has_loc,
                    llm_output=last_hidden.to(prompt_embeds.dtype),
                    labels=labels,
                    input_ids=inputs["input_ids"],
                )

        data_dict["loss"]      = qwen_3d_out["loss"] + 0.1 * loss_loc
        data_dict["loss_nce"]  = loss_loc
        data_dict["loss_attn"] = torch.tensor(0.0, device=device)
        return data_dict


    @torch.no_grad()
    def generate(
        self,
        data_dict,
        use_nucleus_sampling=False,
        num_beams=1,
        max_new_tokens=128,
        min_length=1,
        top_p=0.9,
        repetition_penalty=3.0,
        length_penalty=1.0,
        num_captions=1,
        temperature=1.0,
    ):
        device = self.device
        self.eval()
        if self.pretrain:
            return self.generate_pretrain(data_dict)

        with torch.cuda.amp.autocast(dtype=torch.bfloat16):
            scene_input = {
                "coord":     data_dict["coord"],
                "feat":      data_dict["feat"],
                "obj_locs":  data_dict["obj_locs"],
                "grid_size": 0.01,
                "scene_id":  data_dict["scene_id"],
                "ds":        data_dict["ds"],
                "max_range": data_dict["max_range"],
                "min_range": data_dict["min_range"],
            }

            prompt_embeds, prompt_mask = self._get_prompt_embeddings(
                data_dict["prompt"], device
            )

            (image_embeds,
            scene_context,
            vis_feats_counts,
            _,
            _,
            loc_tokens,
            has_loc,
            ) = self.forward_3d(
                scene_input=scene_input,
                regions_expected=None,
                prompt_embeddings=prompt_embeds,
                prompt_mask=prompt_mask,
            )

            image_embeds  = image_embeds.to(dtype=prompt_embeds.dtype, device=device)
            scene_context = scene_context.to(dtype=prompt_embeds.dtype, device=device)

            augmented_prompts = []
            for i, prompt in enumerate(data_dict["prompt"]):
                n_vis = vis_feats_counts[i].item()
                hl    = has_loc[i].item()
                augmented_prompts.append(
                    self._build_prompt_string(n_vis, prompt, hl)
                )

            # Generation: no assistant turn, add_generation_prompt=True
            messages = [
                [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
                for prompt in augmented_prompts
            ]

            inputs = self.processor.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                padding=True,
                padding_side="left",   # left-pad for generation
                return_dict=True,
                enable_thinking=False,
                return_tensors="pt",
            ).to(device)

            full_embeds, attn_mask = self._build_full_input_embeds(
                inputs,
                image_embeds,
                scene_context,
                vis_feats_counts,
                device,
                loc_tokens.to(dtype=prompt_embeds.dtype, device=device) \
                    if loc_tokens is not None else None,
            )

            generated_ids = self.qwen_3d.generate(
                inputs_embeds=full_embeds,
                attention_mask=attn_mask,
                max_new_tokens=256,
                repetition_penalty=repetition_penalty,
                pad_token_id=self.pad_token_id,
                eos_token_id=self.processor.tokenizer.eos_token_id,
            )

        answers = self.processor.batch_decode(generated_ids, skip_special_tokens=False)
        answers = [a.replace("<|endoftext|>", "").replace("<|im_end|>", "") for a in answers]
        data_dict["output_txt"] = answers
        return data_dict