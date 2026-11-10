import numpy as np
import torch
import torch.nn as nn
from accelerate.logging import get_logger

from model.build import MODULE_REGISTRY
from model.pcd_backbone_deepstack import PointcloudBackboneDeepstack
#from model.transformers import TransformerEncoderLayer, TransformerSpatialEncoderLayer
from model.utils import calc_pairwise_locs, layer_repeat, _init_weights_bert
# from model.knn_sparsify import Group
from torch.nn.utils.rnn import pad_sequence

logger = get_logger(__name__)


def generate_fourier_features(pos, num_bands=10, max_freq=15, concat_pos=True, sine_only=False):
    # Input: B, N, C
    # Output: B, N, C'
    batch_size = pos.shape[0]
    device = pos.device

    min_freq = 1.0
    # Nyquist frequency at the target resolution:
    freq_bands = torch.linspace(start=min_freq, end=max_freq, steps=num_bands, device=device)

    # Get frequency bands for each spatial dimension.
    # Output is size [n, d * num_bands]
    per_pos_features = pos.unsqueeze(-1).repeat(1, 1, 1, num_bands) * freq_bands
    per_pos_features = torch.reshape(
        per_pos_features, [batch_size, -1, np.prod(per_pos_features.shape[2:])])
    if sine_only:
        # Output is size [n, d * num_bands]
        per_pos_features = torch.sin(np.pi * (per_pos_features))
    else:
        # Output is size [n, 2 * d * num_bands]
        per_pos_features = torch.cat(
            [torch.sin(np.pi * per_pos_features), torch.cos(np.pi * per_pos_features)], dim=-1
        )
    # Concatenate the raw input positions.
    if concat_pos:
        # Adds d bands to the encoding.
        per_pos_features = torch.cat(
            [pos, per_pos_features.expand(batch_size, -1, -1)], dim=-1)
    return per_pos_features




class LearnedAttentionPooling(nn.Module):
    def __init__(self, num_queries, feature_dim):
        super(LearnedAttentionPooling, self).__init__()
        # Learnable query tokens - shape [num_queries, feature_dim]
        self.query_tokens = nn.Parameter(torch.randn(num_queries, feature_dim, device="cuda"))
        
    def forward_old(self, dense_features):
        # Dense features (K, V): [B, num_features, feature_dim]
        # Learnable queries (Q): [num_queries, feature_dim]
        
        B, num_features, _ = dense_features.shape
        queries = self.query_tokens.unsqueeze(0).expand(B, -1, -1)  # Shape: [B, num_queries, feature_dim]
        
        # Q * K^T, softmax
        attention_scores = torch.bmm(queries, dense_features.transpose(1, 2))  # Shape: [B, num_queries, num_features]
        attention_weights = torch.softmax(attention_scores, dim=-1)  # Shape: [B, num_queries, num_features]
        
        # Mult with V
        output = torch.bmm(attention_weights, dense_features)  # Shape: [B, num_queries, feature_dim]
        
        return output


    def forward(self, dense_features, attention_mask=None):
        """
        dense_features: [B, num_features, feature_dim]
        attention_mask: [B, num_features] with 1s for valid tokens and 0s for padding
        """
        B, num_features, _ = dense_features.shape
        queries = self.query_tokens.unsqueeze(0).expand(B, -1, -1)  # [B, num_queries, feature_dim]

        # QK^T
        attention_scores = torch.bmm(queries, dense_features.transpose(1, 2))  # [B, num_queries, num_features]

        if attention_mask is not None:
            # Mask out padded positions by setting them to a large negative value before softmax
            attention_mask = attention_mask.unsqueeze(1)  # [B, 1, num_features]
            attention_scores = attention_scores.masked_fill(attention_mask == 0, float('-inf'))

        attention_weights = torch.softmax(attention_scores, dim=-1)  # [B, num_queries, num_features]
        output = torch.bmm(attention_weights, dense_features)  # [B, num_queries, feature_dim]

        return output


class Voxel3DPositionalEncoding(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        # Separate MLPs for each axis to preserve spatial structure
        self.pos_mlp = nn.Sequential(
            nn.Linear(3, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model)
        )
    
    def forward(self, coords):
        # features: (B, N, d_encoder)
        # coords:   (B, N, 3) — raw xyz, normalize first
        pos_emb = self.pos_mlp(coords)       # (B, N, d_encoder)
        return pos_emb            # fuse before projector

def interleave_tensors(t1, t2):
    # t1, t2: (N, d)
    if len(t1.shape) == 1:
        out = torch.stack([t1, t2], dim=1)
        return out.reshape(2 * t1.shape[0])   
    N, d = t1.shape
    out = torch.stack([t1, t2], dim=1)  # (N, 2, d)
    return out.reshape(2 * N, d)   

import math
@MODULE_REGISTRY.register()
class GS_SceneSplat_Wrapper_Deepstack(nn.Module):
    # Open-vocabulary, Embodied-token, 3D-agent
    def __init__(self, cfg):
        super().__init__()
        
        # pcd backbone
        self.scene_feat_dim = getattr(cfg, 'scene_feat_dim', 1024)
        self.final_layer_idx = getattr(cfg, 'final_layer_idx', -1)
        
        
        self.scene_transformer = PointcloudBackboneDeepstack(cfg.backbone, dino=self.scene_feat_dim)
        self.voxel3DPositionalEncoding_layer = Voxel3DPositionalEncoding(d_model=self.scene_feat_dim)
        # vision3d.pos_coord_norm — map coords from the [0,1000] scene frame to
        # [-1,1] before ANY positional MLP. Default False = legacy behaviour, which
        # feeds raw [0,1000] into nn.Linear(3, d) and makes the positional term
        # ~132x larger than the features it is added to (it carries ~100% of the
        # variance of scene_feats at init, i.e. the features are drowned out until
        # training shrinks the MLP by two orders of magnitude). Shapes are
        # unchanged either way, so checkpoints stay compatible across the flag.
        self.pos_coord_norm = bool(getattr(cfg, 'pos_coord_norm', False))
        
        self.required_feat_dim = getattr(self.scene_transformer, "expected_feat_dim", None)

        logger.info("Build 3D module: GS_SceneSplat_Wrapper")
        #self.max_layers=[0,0,0]

       

    @property
    def device(self):
        return list(self.parameters())[0].device

    def unpad_and_batch_from_all_one_padding(self, data_dict):
        coords = data_dict["coord"]  # (B, N, 3)
        feats = data_dict["feat"]    # (B, N, C)
        
        B, N, _ = coords.shape
        
        # Create a mask for all valid points across the batch
        mask = ~(coords == 100.0).all(dim=-1)  # (B, N)
        
        # Apply the mask
        coords_cat = coords[mask]  # (num_valid_points, 3)
        feats_cat = feats[mask]    # (num_valid_points, C)
        
        # Generate batch indices
        batch_range = torch.arange(B, device=coords.device).unsqueeze(1)  # (B, 1)
        batch_ids = batch_range.expand(-1, N)[mask]  # (num_valid_points,)
    
        dev = coords.device
        return {
            "coord": coords_cat.to(dev),
            "feat": feats_cat.to(dev),
            "batch": batch_ids.to(dev),
            "grid_size": 0.01
        }



    def fourier_positional_encoding_3d(self, xyz, num_freqs=16, include_input=False):
        """
        xyz: (N, 3) tensor with coordinates (x, y, z), assumed normalized to [0,1] or [-1,1]
        num_freqs: number of frequency bands
        include_input: whether to include raw xyz in output

        returns: (N, d) where d = 3 * 2 * num_freqs (+3 if include_input)
        """
        N, dim = xyz.shape
        assert dim == 3, "Input must be (N, 3)"

        # Create frequency bands (log scale)
        freqs = 2 ** torch.arange(num_freqs, dtype=xyz.dtype, device=xyz.device)  # (F,)

        # Expand for broadcasting
        xyz = xyz.unsqueeze(-1)            # (N, 3, 1)
        freqs = freqs.view(1, 1, -1)       # (1, 1, F)

        # Apply Fourier features
        xyz_proj = 2 * math.pi * xyz * freqs   # (N, 3, F)

        sin = torch.sin(xyz_proj)
        cos = torch.cos(xyz_proj)

        # Concatenate sin and cos
        features = torch.cat([sin, cos], dim=-1)  # (N, 3, 2F)

        # Flatten last two dims
        features = features.view( N, -1)  # (B * N, 3 * 2F)

        # Optionally include raw coords
        if include_input:
            features = torch.cat([xyz.squeeze(-1), features], dim=-1)

        return features
    
    def fourier_positional_encoding_3d_batch(self, xyz, num_freqs=16, include_input=False):
        """
        xyz: (B, N, 3) tensor with coordinates (x, y, z)
        num_freqs: number of frequency bands
        include_input: whether to include raw xyz in output

        returns: (B, N, d) where d = 3 * 2 * num_freqs (+3 if include_input)
        """
        B, N, dim = xyz.shape
        assert dim == 3, "Input must be (B, N, 3)"

        # Create frequency bands
        freqs = 2 ** torch.arange(num_freqs, dtype=xyz.dtype, device=xyz.device)  # (F,)

        # Expand for broadcasting
        xyz_expanded = xyz.unsqueeze(-1)      # (B, N, 3, 1)
        freqs = freqs.view(1, 1, 1, -1)       # (1, 1, 1, F)

        # Apply Fourier features
        xyz_proj = 2 * math.pi * xyz_expanded * freqs   # (B, N, 3, F)

        sin = torch.sin(xyz_proj)
        cos = torch.cos(xyz_proj)

        # Concatenate sin and cos
        features = torch.cat([sin, cos], dim=-1)  # (B, N, 3, 2F)

        # Flatten last two dims
        features = features.view(B, N, -1)  # (B, N, 3 * 2F)

        # Optionally include raw coords
        if include_input:
            features = torch.cat([xyz, features], dim=-1)  # (B, N, 3 + 3*2F)

        return features

    def forward_not_interleave(self, data_dict, infonce_needed: bool | None=True):
        dict_batched_unpadded = self.unpad_and_batch_from_all_one_padding(data_dict)
        data_dict["region_feats_expected"]=None
        if self.required_feat_dim is not None:
            feat = dict_batched_unpadded["feat"]
            if feat.shape[-1] > self.required_feat_dim:
                dict_batched_unpadded["feat"] = feat[:, :self.required_feat_dim]
            elif feat.shape[-1] < self.required_feat_dim:
                pad_width = self.required_feat_dim - feat.shape[-1]
                padding = torch.zeros(feat.shape[0], pad_width, device=feat.device, dtype=feat.dtype)
                dict_batched_unpadded["feat"] = torch.cat([feat, padding], dim=-1)
        #out_dict = self.scene_transformer(dict_batched_unpadded, data_dict["scene_id"])
        lang, batch_ids, coord, pcd_logs, gt_feats, other_feats = self.scene_transformer(dict_batched_unpadded, data_dict["scene_id"], [data_dict["obj_locs"],  data_dict["min_range"],  data_dict["max_range"]], infonce_needed)

        #scene_tokens = [out_dict["hidden_states"][-1], out_dict["hidden_states"][-2], out_dict["hidden_states"][-3]]
        
        '''
        scene_tokens = []
        layer_to_process = out_dict
        i=-1
        scene_feats, batch_ids = out_dict["hidden_states"][i]
        min_range_t = data_dict["min_range"].to(batch_ids.device)
        min_range_t = min_range_t[batch_ids.view(-1)]
        
        max_range_t = data_dict["max_range"].to(batch_ids.device)
        max_range_t = max_range_t[batch_ids.view(-1)]
        coord_1000 = (layer_to_process["coord"] - min_range_t) * 1000 / (max_range_t - min_range_t) 
        # pos_coord_norm: [0,1000] -> [-1,1] before the positional MLP (see __init__)
        _pos_in = (coord_1000 / 500.0 - 1.0) if self.pos_coord_norm else coord_1000
        scene_feats += self.voxel3DPositionalEncoding_layer( _pos_in)
        
        
        data_dict["scene_tokens"] = (scene_feats, batch_ids)
        '''
        min_range_t = data_dict["min_range"].to(batch_ids.device)
        min_range_t = min_range_t[batch_ids.view(-1)]
        
        max_range_t = data_dict["max_range"].to(batch_ids.device)
        max_range_t = max_range_t[batch_ids.view(-1)]
        coord_1000 = (coord - min_range_t) * 1000 / (max_range_t - min_range_t) 
        #lang_with_pos  = interleave_tensors(lang, self.voxel3DPositionalEncoding_layer(coord_1000))
        #data_dict["scene_tokens"] = (lang_with_pos, interleave_tensors(batch_ids, batch_ids))
        data_dict["scene_tokens"] = (lang, batch_ids, coord_1000)
        # Todo - here check prompt dict -if obj_locs not [-100,-100,-100] -> encode with the pos loc and pass as token to LLM prompt -replace token
        #filtered_locs = [torch.Tensor(loc) for loc in data_dict['obj_locs'] if loc[0] >=0]
        #if len(filtered_locs) == 0:
        #    data_dict["obj_locs"] = []
        #else:data_dict["obj_locs"] = self.voxel3DPositionalEncoding_layer(torch.stack(filtered_locs, dim=0).to(coord.device).to(coord_1000.dtype))
        return data_dict, pcd_logs, gt_feats, other_feats
    
    
    '''
    Here we interleave locations of voxels and their sem feats
    '''
    def forward(self, data_dict, regions_expected: torch.Tensor | None=None, infonce_needed: bool | None=True, interleave: bool | None=True):
        if not interleave:
            return self.forward_not_interleave(data_dict, infonce_needed)
        dict_batched_unpadded = self.unpad_and_batch_from_all_one_padding(data_dict)
        data_dict["region_feats_expected"]=None
        if self.required_feat_dim is not None:
            feat = dict_batched_unpadded["feat"]
            if feat.shape[-1] > self.required_feat_dim:
                dict_batched_unpadded["feat"] = feat[:, :self.required_feat_dim]
            elif feat.shape[-1] < self.required_feat_dim:
                pad_width = self.required_feat_dim - feat.shape[-1]
                padding = torch.zeros(feat.shape[0], pad_width, device=feat.device, dtype=feat.dtype)
                dict_batched_unpadded["feat"] = torch.cat([feat, padding], dim=-1)
        #out_dict = self.scene_transformer(dict_batched_unpadded, data_dict["scene_id"])
        lang, batch_ids, coord, pcd_logs, gt_feats, other_feats = self.scene_transformer(dict_batched_unpadded, data_dict["scene_id"], [data_dict["obj_locs"],  data_dict["min_range"],  data_dict["max_range"]], infonce_needed)

        #scene_tokens = [out_dict["hidden_states"][-1], out_dict["hidden_states"][-2], out_dict["hidden_states"][-3]]
        
        '''
        scene_tokens = []
        layer_to_process = out_dict
        i=-1
        scene_feats, batch_ids = out_dict["hidden_states"][i]
        min_range_t = data_dict["min_range"].to(batch_ids.device)
        min_range_t = min_range_t[batch_ids.view(-1)]
        
        max_range_t = data_dict["max_range"].to(batch_ids.device)
        max_range_t = max_range_t[batch_ids.view(-1)]
        coord_1000 = (layer_to_process["coord"] - min_range_t) * 1000 / (max_range_t - min_range_t) 
        # pos_coord_norm: [0,1000] -> [-1,1] before the positional MLP (see __init__)
        _pos_in = (coord_1000 / 500.0 - 1.0) if self.pos_coord_norm else coord_1000
        scene_feats += self.voxel3DPositionalEncoding_layer( _pos_in)
        
        
        data_dict["scene_tokens"] = (scene_feats, batch_ids)
        '''
        min_range_t = data_dict["min_range"].to(batch_ids.device)
        min_range_t = min_range_t[batch_ids.view(-1)]
        
        max_range_t = data_dict["max_range"].to(batch_ids.device)
        max_range_t = max_range_t[batch_ids.view(-1)]
        coord_1000 = (coord - min_range_t) * 1000 / (max_range_t - min_range_t) 
        lang_with_pos  = interleave_tensors(lang, self.voxel3DPositionalEncoding_layer(coord_1000))
        data_dict["scene_tokens"] = (lang_with_pos, interleave_tensors(batch_ids, batch_ids))
        # Todo - here check prompt dict -if obj_locs not [-100,-100,-100] -> encode with the pos loc and pass as token to LLM prompt -replace token
        filtered_locs = [torch.Tensor(loc) for loc in data_dict['obj_locs'] if loc[0] >=0]
        if len(filtered_locs) == 0:
            data_dict["obj_locs"] = []
        else:data_dict["obj_locs"] = self.voxel3DPositionalEncoding_layer(torch.stack(filtered_locs, dim=0).to(coord.device).to(coord_1000.dtype))
        return data_dict, pcd_logs, gt_feats, other_feats
    

