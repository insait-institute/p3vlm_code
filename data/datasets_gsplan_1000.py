import glob
import json
import os
import random
import zlib

import cv2
import nltk
import numpy as np
import pandas as pd
import pickle
import torch
from accelerate.logging import get_logger
from einops import rearrange
from scipy import sparse
from scipy.spatial.transform import Rotation as R
from torch.utils.data import Dataset

from .build import DATASET_REGISTRY
from .data_utils import build_rotate_mat, construct_bbox_corners, convert_pc_to_box, \
                        eval_ref_one_sample, get_sqa_question_type, preprocess_2d
from .eai import CLIPORT_ACTION_SPACE_TOKENIZE, HABITAT_ACTION_SPACE, HABITAT_ACTION_SPACE_TOKENIZE, \
                 _DUMMY_CLIPORT_ACTION, _extract_between, shapenetcore_pp
from .text_pool import *

logger = get_logger(__name__)

# len(tokenized_sentence) / len(sentence)
LLAMA_TOKEN_SENT_RATIO = 0.24


def _warn(msg):
    """Worker-safe warning: accelerate's logger RAISES if the distributed state is
    not initialised, and dataset code runs inside dataloader workers."""
    try:
        logger.warning(msg)
    except Exception:
        print(f"WARNING: {msg}", flush=True)


LEOMIX_REQUIRED_KEYS = [
    'source',
    'prompt',
    'obj_fts',
    # 'obj_masks',   # this is filled by dataset wrapper
    'obj_locs',
    'anchor_locs',
    'anchor_orientation',
    'img_fts',   # currently hardcode to 224x224
    'img_masks',
    'output_gt',
]

GSMIX_REQUIRED_KEYS = [
    'source',
    'scene_id',
    'prompt',
    'feat',
    'coord',
    'grid_size',
    # 'obj_masks',   # this is filled by dataset wrapper
    'obj_locs',
    'anchor_locs',
    'anchor_orientation',
    'img_fts',   # currently hardcode to 224x224
    'img_masks',
    'output_gt',
    "obj_cap",
    "ds",
    "regions_expected",
    "region_feats_expected_mask",
    "min_range",
    "max_range"
]

Bbox_template = '''
    {
        "Bounding Box": {
            "object_type": "<str>",
            "position_x": "<float>",
            "position_y": "<float>",
            "position_z": "<float>",
            "angle_z": "<float>",
            "scale_x": "<float>",
            "scale_y": "<float>",
            "scale_z": "<float>"
        },
        "Bounding Box Id": "<int>"
    }
'''

Artic_template = '''
   {
        "Articulation": {
            "axis_x": "<float>",
            "axis_y": "<float>",
            "axis_z": "<float>",
            "motion_type": "<rotation|translation>",
            "origin_x": "<float>",
            "origin_y": "<float>",
            "origin_z": "<float>"
        }
        "Articulation Id": "<int>"
    }
'''

Answer_template = '''
    {
        "Answer": {
            "answer": "<str>"
        }
        "Answer Id": "<int>"
    }
'''

Bbox_template_fillable = '''
{{
    "Bounding Box": {{
        "object_type": "{object_type}",
        "position_x": {position_x},
        "position_y": {position_y},
        "position_z": {position_z},
        "angle_z": {angle_z},
        "scale_x": {scale_x},
        "scale_y": {scale_y},
        "scale_z": {scale_z}
    }},
    "Bounding Box Id": {box_id}
}}
'''

Artic_template_fillable = '''
{{
    "Articulation": {{
        "axis_x": {axis_x},
        "axis_y": {axis_y},
        "axis_z": {axis_z},
        "motion_type": "{motion_type}",
        "origin_x": {origin_x},
        "origin_y": {origin_y},
        "origin_z": {origin_z}
    }},
    "Articulation Id": {artic_id}
}}
'''


Answer_template_fillable = '''
{{
    "Answer": {{
        "answer": "{answer}"
    }},
    "Answer Id": {answer_id}
}}
'''
from typing import List, Tuple
def is_inside_obb(points, center, rotation, half_sizes):
    """
    points: (N, 3)
    """
    local = (points - center) @ rotation
    return (local.abs() <= half_sizes).all(dim=-1)

def sample_points_in_obb(center, rotation, half_sizes, num_points):
    local = (torch.rand(num_points, 3, device=center.device) * 2 - 1) * half_sizes
    return local @ rotation.T + center

def sample_coords_with_posneg_mask(
    obbs: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    num_pos: int = 16,
    num_neg: int = 32,
    neg_scale: float = 2.0,
    oversample: int = 4,
):
    """
    Returns:
        coords:   (M, 3)
        pos_mask:(M,)  True = positive, False = negative
    """
    coords_all = []
    pos_mask_all = []

    for center, rotation, half_sizes in obbs:
        device = center.device

        # ---------- POSITIVES ----------
        pos_pts = sample_points_in_obb(
            center, rotation, half_sizes, num_pos
        )
        coords_all.append(pos_pts)
        pos_mask_all.append(torch.ones(num_pos, dtype=torch.bool, device=device))

        # ---------- NEGATIVES ----------
        expanded_half = half_sizes * neg_scale
        num_try = num_neg * oversample

        local = (torch.rand(num_try, 3, device=device) * 2 - 1) * expanded_half
        world = local @ rotation.T + center

        inside = is_inside_obb(world, center, rotation, half_sizes)
        neg_pts = world[~inside]

        if neg_pts.shape[0] < num_neg:
            raise RuntimeError(
                "Not enough negatives — increase oversample or neg_scale"
            )

        neg_pts = neg_pts[:num_neg]
        coords_all.append(neg_pts)
        pos_mask_all.append(torch.zeros(num_neg, dtype=torch.bool, device=device))

    coords = torch.cat(coords_all, dim=0)        # (M, 3)
    pos_mask = torch.cat(pos_mask_all, dim=0)    # (M,)

    return coords, pos_mask
########################################################
########################################################
#### GS VLM 
########################################################

@DATASET_REGISTRY.register()
class GSBase(Dataset):
    r""" Unified input format:
    
    <output_gt>: response label, will be appended to input sequence for computing loss during training
    """

    prompt = "You are an AI visual assistant situated in a 3D scene. {situation}"
    task_prompt = "USER: {instruction}{location_phrase} ASSISTANT:" #"</scene> USER: {instruction}{location_phrase}"
    
    prompt = "{situation}"
    task_prompt = "{instruction}{location_phrase} Answer following the given template:" #"</scene> USER: {instruction}{location_phrase}"


    def __init__(self, cfg, pc_size=200_000):
        super().__init__()
        self.json_structure = getattr(cfg, 'json_structure', False)
        self.pc_size = cfg["dataset_wrapper_args"]["max_obj_len"] if "dataset_wrapper_args" in cfg and "max_obj_len" in cfg["dataset_wrapper_args"] else pc_size
        # Where the 3D point prompt sits on the target object (data.prompt_point):
        #   'center'  -> the GT OBB centre (legacy behaviour)
        #   'surface' -> a gaussian that actually lies ON the object, taken from
        #                instance.npy. Train: resampled every epoch (augmentation);
        #                val/test: deterministic per (scene, object) so eval is
        #                reproducible. Falls back to 'center' if instance labels
        #                are missing for a scene/object.
        self.prompt_point = str(getattr(getattr(cfg, 'data', {}), 'prompt_point', 'center')).lower()

    VALID_ASSETS = [
        "coord",
        "color",
        "normal",
        "quat",
        "scale",
        "opacity",
        "instance",      # needed for prompt_point='surface' (index-aligned to coord)
    ]
    _warned_no_instance = set()

    def _pick_prompt_point(self, scan_dict, obj_id, obb_norm, scan_id):
        """The 3D point prompt, in the [0,1000] scene frame (int64, shape (3,)).

        data.prompt_point:
          'center'  -> the GT OBB centre (obb_norm[:3]) — legacy behaviour.
          'surface' -> the coordinate of a gaussian that actually belongs to the
                       object (instance == obj_id), i.e. a point ON its surface,
                       which is what a real user/agent prompt looks like.

        Determinism: train picks a fresh gaussian each epoch (free augmentation);
        val/test read the per-object point that load_gs_scene chose from the FULL
        cloud before subsampling, so the prompt is fixed and eval is reproducible
        across runs and workers. Picking here instead would not be stable — the
        subsample drops ~half the gaussians, so the candidate set itself varies.

        Any failure (no instance.npy for the scene, or the object's gaussians all
        dropped by the 90k subsample) falls back to the OBB centre.
        """
        if getattr(self, "prompt_point", "center") != "surface":
            return obb_norm[:3]
        inst = scan_dict.get("instance", None)
        if inst is None:
            if scan_id not in GSBase._warned_no_instance:
                GSBase._warned_no_instance.add(scan_id)
                _warn(f"[prompt_point=surface] no instance labels for {scan_id} "
                      f"-> falling back to OBB centre (run tools/download_scannet_gs.sh)")
            return obb_norm[:3]

        def _to_scene_frame(p):
            mn = np.asarray(scan_dict["min_range"], dtype=np.float64)
            rng = np.maximum(np.asarray(scan_dict["max_range"], dtype=np.float64) - mn, 1e-6)
            return np.clip(((np.asarray(p, dtype=np.float64) - mn) / rng) * 1000.0,
                           0, 1000).astype(np.int64)

        if self.split != 'train':
            p = scan_dict.get("prompt_points", {}).get(int(obj_id), None)
            return obb_norm[:3] if p is None else _to_scene_frame(p)

        member = (inst == int(obj_id)).nonzero(as_tuple=True)[0]
        if member.numel() == 0:
            return obb_norm[:3]          # object subsampled away / id absent
        j = int(member[torch.randint(member.numel(), (1,)).item()])
        return _to_scene_frame(scan_dict["coord"][j].numpy())

    @staticmethod
    def get_prompts(instruction, situation="", location_phrase="", location="", task="<|task|>", dialogue=None, json_structure=True):
        task_prompt = GSBase.task_prompt.format(instruction=instruction, location_phrase = location_phrase) if dialogue is None else dialogue
        if not json_structure:
            return {'prompt': GSBase.prompt.format(situation=situation) + instruction}
        if task == "<|task:bbox|>":
            task_prompt += Bbox_template
        elif task == "<|task:articulation|>":
            task_prompt += Artic_template
        elif task == "<|task:question|>":
            task_prompt += Answer_template
        return {
            'prompt': GSBase.prompt.format(situation=situation)  + task_prompt}

    @staticmethod
    def check_output_and_fill_dummy(data_dict):
        
        if 'anchor_orientation' not in data_dict:
            data_dict['anchor_orientation'] = torch.zeros(4)
            data_dict['anchor_orientation'][-1] = 1   # xyzw
        if 'img_fts' not in data_dict:
            data_dict['img_fts'] = torch.zeros(3, 224, 224)   # currently hardcode to 224x224
        if 'img_masks' not in data_dict:
            data_dict['img_masks'] = torch.LongTensor([0]).bool()

        for key in GSMIX_REQUIRED_KEYS:
            if key not in data_dict:
                raise ValueError(f"Key {key} is missing in LeoMix data_dict")
        return data_dict

    

    

    def load_gs_scene(self, scan_id, dataset_base_dir):
        if self.split == "train":
            candidate_splits = ["train", "val", "test"]
        else:
            candidate_splits = ["val", "train", "test"]

        data_path, assets = None, None
        for split in candidate_splits:
            if len(os.listdir(os.path.join(self.scannet_base, split))) == 1:
                candidate = os.path.join(self.scannet_base, split, split, scan_id)
            else:
                candidate = os.path.join(self.scannet_base, split, scan_id)
            if os.path.isdir(candidate):
                candidate_assets = [f for f in os.listdir(candidate) if f.endswith(".npy")]
                if candidate_assets:
                    data_path = candidate
                    assets = candidate_assets
                    break
        
        if data_path is not None and assets is not None:
            data_dict = {}
            for asset in assets:
                key = asset[:-4]
                if key not in self.VALID_ASSETS:
                    continue
                data_dict[key] = np.load(os.path.join(data_path, asset))

            data_dict["grid_size"] = torch.full((len(data_dict["coord"]),), 0.01, dtype=torch.float32)
            data_dict["coord"] = torch.tensor(data_dict["coord"].astype(np.float32))
            data_dict['scene_center'] = (data_dict["coord"].max(0)[0] + data_dict["coord"].min(0)[0]) / 2
            #data_dict["coord"] -= data_dict['scene_center']
            max_range = data_dict["coord"].max(0).values.numpy()
            min_range = data_dict["coord"].min(0).values.numpy()
            #data_dict["coord"] = data_dict["coord"] / (max_range + 1e-6)
            data_dict["color"] = torch.tensor(data_dict["color"].astype(np.float32) / 127.5 - 1)
            #data_dict["normal"] = torch.tensor(data_dict["normal"].astype(np.float32))
            data_dict["quat"] = torch.tensor(data_dict["quat"].astype(np.float32))
            data_dict["scale"] = torch.tensor(data_dict["scale"].astype(np.float32))
            data_dict["opacity"] = torch.tensor(data_dict["opacity"].astype(np.float32))
            data_dict["opacity"] = data_dict["opacity"].unsqueeze(1) if data_dict["opacity"].dim() == 1 else data_dict["opacity"]

            N = data_dict["coord"].shape[0]
            indices = torch.randperm(N)[:min(N, self.pc_size)]

            merged = torch.cat([
                data_dict["color"],
                data_dict["opacity"],
                data_dict["quat"],
                data_dict["scale"],

                #data_dict["normal"],
            ], dim=-1)

            # Per-gaussian instance ids (prompt_point='surface'). instance.npy is
            # index-aligned to coord.npy, so it MUST be subsampled with the same
            # `indices` to stay aligned. Absent/mismatched -> None (falls back to
            # the OBB centre in _pick_prompt_point).
            inst = data_dict.get("instance", None)
            if inst is not None:
                inst = torch.as_tensor(np.asarray(inst).reshape(-1).astype(np.int64))
                if inst.shape[0] != N:
                    _warn(f"[prompt_point] instance/coord length mismatch for {scan_id} "
                          f"({inst.shape[0]} vs {N}) -> ignoring instance labels")
                    inst = None

            # Deterministic per-object prompt point, chosen from the FULL cloud
            # BEFORE the random subsample above. `indices` both shuffles and drops
            # ~half the gaussians (scenes here are 50k-290k vs pc_size 90k), so a
            # seeded pick made *after* subsampling still lands on a different
            # gaussian every run — which silently made val/test prompts, and hence
            # the val metric and best.pth selection, non-reproducible.
            # Keyed by (scan_id, obj_id) so it is stable across runs and workers.
            # Train ignores this and re-draws per epoch (see _pick_prompt_point).
            prompt_points = {}
            if inst is not None:
                inst_np = inst.numpy()
                coord_np = data_dict["coord"].numpy()
                order = np.argsort(inst_np, kind="stable")
                uniq, starts, counts = np.unique(
                    inst_np[order], return_index=True, return_counts=True
                )
                for oid, start, count in zip(uniq, starts, counts):
                    seed = zlib.crc32(f"{scan_id}|{int(oid)}".encode()) & 0xFFFFFFFF
                    k = int(np.random.default_rng(seed).integers(int(count)))
                    prompt_points[int(oid)] = coord_np[order[start + k]].copy()

            return {
                "feat": merged[indices].to("cpu"),
                "coord": data_dict["coord"][indices].to("cpu"),
                "grid_size": data_dict["grid_size"][indices].to("cpu"),
                "instance": inst[indices].to("cpu") if inst is not None else None,
                "prompt_points": prompt_points,
                "scene_center": data_dict['scene_center'],
                "max_range": max_range,
                "min_range": min_range,
            }

        return self._load_scannet_scene_from_pcd(scan_id)

    def _load_gs_scene_from_pcd(self, scan_id, dataset_base_dir):
        pcd_path = os.path.join(dataset_base_dir, 'scan_data', 'pcd_with_global_alignment', f'{scan_id}.pth')
        if not os.path.exists(pcd_path):
            raise FileNotFoundError(f"Gaussian assets and raw point cloud are both missing for {scan_id}")

        points, colors, *_ = torch.load(pcd_path)
        coords = torch.from_numpy(points.astype(np.float32))
        colors = torch.from_numpy(colors.astype(np.float32)) / 127.5 - 1

        num_pts = coords.shape[0]
        opacity = torch.ones(num_pts, 1, dtype=torch.float32)
        quat = torch.zeros(num_pts, 4, dtype=torch.float32)
        quat[:, -1] = 1.0
        scale = torch.ones(num_pts, 3, dtype=torch.float32)
        normal = torch.zeros(num_pts, 3, dtype=torch.float32)
        grid_size = torch.full((num_pts,), 0.01, dtype=torch.float32)

        scene_center = (coords.max(0)[0] + coords.min(0)[0]) / 2
        coords = coords - scene_center

        merged = torch.cat([colors, opacity, quat, scale, normal], dim=-1)
        indices = torch.randperm(num_pts)[:min(num_pts, self.pc_size)]

        return {
            "feat": merged[indices].to("cpu"),
            "coord": coords[indices].to("cpu"),
            "grid_size": grid_size[indices].to("cpu"),
            "scene_center": scene_center,
        }

    def preprocess_pcd_scene_strategy(self,  obj_loc, return_anchor=False, situation=None, rot_aug=True):
        # rotate scene
        rot_matrix = None #build_rotate_mat(self.split, rot_aug=rot_aug)

        if situation is not None:
            # include location and orientation
            pos, ori = situation
            if rot_matrix is None:
                pos_new = pos
                ori_new = ori
            else:
                pos_new = pos.reshape(1, 3) @ rot_matrix.transpose()
                pos_new = pos_new.reshape(-1)
                ori_new = R.from_quat(ori).as_matrix()
                ori_new = rot_matrix @ ori_new
                ori_new = R.from_matrix(ori_new).as_quat()
                ori_new = ori_new.reshape(-1)
            anchor_locs = (pos_new.tolist(), ori_new)
        elif return_anchor:
            anchor_locs = torch.from_numpy(np.array(obj_loc)).float()
        else:
            anchor_locs = torch.zeros(3)

        return anchor_locs

    def _split_sentence(self, sentence, max_length, prefix=''):
        # only split during training
        if self.split == 'train' and len(prefix + sentence) > max_length:
            all_caps = []
            sents = sentence.split('. ')
            tmp = prefix
            for i in range(len(sents)):
                if len(tmp + sents[i] + '. ') > max_length:
                    all_caps.append(tmp)
                    tmp = prefix
                tmp += sents[i] + '. '

            all_caps.append(tmp)   # last chunk

            # final check
            ret = []
            for cap in all_caps:
                if len(cap) <= max_length:
                    ret.append(cap)
            return ret
        else:
            return [prefix + sentence]


# instruction tuning

@DATASET_REGISTRY.register()
class GSScan2Cap(GSBase):
    instruction_pool = Leo_objcap_instruction_pool

    def __init__(self, cfg, split):
        super().__init__(cfg)
        self.infonce_loss = cfg.vision3d.use_infonce_loss
        self.scannet_base = cfg.data.gs_scan2cap.scannet_base
        self.num_points = cfg.data.gs_scan2cap.num_points
        self.max_obj_len = cfg.data.gs_scan2cap.max_obj_len
        self.max_caption_length = int(cfg.llm.max_out_len / LLAMA_TOKEN_SENT_RATIO)

        if split == 'train':
            self.split = 'train'
            self.pc_type = 'gt'
        else:
            self.split = 'val'
            self.pc_type = "pred" # getattr(cfg.data.gs_scan2cap, 'pc_type', 'gt')

        self.iou_threshold = getattr(cfg.data.gs_scan2cap, 'iou_thres', 0.5)

        logger.info(f"Loading GSScan2Cap {split}-set language")
        self.scan_ids, self.lang_data, self.corpus_cache = self.load_anno(cfg.data.gs_scan2cap.anno_dir)
        # scan_ids may be repeatitive
        logger.info(f"Finish loading GSScan2Cap {split}-set language, collected {len(self.scan_ids)} data")

        self.scan_data = {}

    def load_anno(self, anno_dir):
        scan_ids = []
        scan_caps = []
        corpus_cache = []
        anno_file = os.path.join(anno_dir, f'scanrefer_{self.split}_obb.json')
        json_data = pd.read_json(anno_file)
        
        for _, item in json_data.iterrows():
            scan_id = item['scene_id']
            if scan_id is None:
                continue
            obj_id = int(item['target_id'])
            bbox = item.get('obb (pos_x,_y,_z,angle_z,scale_x,_y,_z)')
            obj_label = item.get('instance_type')
            if bbox is None:
                bbox = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
            obj_loc = item.get('obj_loc')
            if obj_loc is None:
                obj_loc = [0.0, 0.0, 0.0]
            obj_name = item['instance_type']
            key = f'{scan_id}|{obj_id}|{obj_name}'
            if self.split != 'train' and key in corpus_cache:
                continue
            # only evaluate once per obj instance
            corpus_cache.append(key)
            cap = item['utterance']
            all_caps = self._split_sentence(
                sentence='. '.join(cap.split('. ')[1:]),
                max_length=self.max_caption_length,
                prefix=cap.split('. ')[0] + '. ',
            )
            #all_caps = [item["instance_type"]]
            for c in all_caps:
                scan_ids.append(item['scene_id'])
                scan_caps.append({
                    'obj_id': item['target_id'],
                    'caption': c,
                    "obj_label": obj_label,
                    'obj_loc': obj_loc,
                    'obb': bbox,
                })
        #breakpoint()
        return scan_ids, scan_caps, corpus_cache

    def __len__(self):
        return len(self.scan_ids)

    def __getitem__(self, index):
        scan_id = self.scan_ids[index]
        lang_meta = self.lang_data[index]
        obj_id = lang_meta['obj_id']
        obj_caption = lang_meta['caption']
        corpus_key = self.corpus_cache[index]
        # load pcds
        if scan_id not in self.scan_data:
            self.scan_data[scan_id] = self.load_gs_scene(scan_id, self.scannet_base)
        scan_dict = self.scan_data[scan_id]

        obb = np.array(lang_meta['obb'])
        #lang_meta['bbox'][:3] -= np.array(scan_dict["scene_center"])
        #lang_meta['bbox'][:3] /= (scan_dict["max_range"] + 1e-6)
        pos_range = scan_dict["max_range"] - scan_dict["min_range"]
        obb[:3] = ((obb[:3] - scan_dict["min_range"]) / pos_range) * 1000
        # Scale values: just ratio relative to the scene size, no offset subtraction.
        # Subtracting min_range here treats an extent like a position and made ~38%
        # of the emitted widths negative.
        obb[4:] = (obb[4:] / pos_range) * 1000
        obb = obb.astype(np.int64)

        # The 3D point prompt: a gaussian that actually lies ON the object
        # (data.prompt_point: center|surface). NOTE this same point is used for
        # obj_locs/anchor_locs below — the text prompt and the visual query MUST
        # agree, otherwise the LLM is told one location and the 3D branch another.
        point = self._pick_prompt_point(scan_dict, obj_id, obb, scan_id)

        data_dict = self.get_prompts(
            instruction=f"Classify and describe in 1 sentence the object located at the given 3D point <|box_start|>({point[0]},{point[1]},{point[2]}),<|box_end|>.",
            json_structure=False,
            task="<|task:question|>"
        )
        data_dict.update({
            'source': "scannet",
            'scene_id': scan_id,
            'feat': scan_dict["feat"],
            'coord': scan_dict["coord"],
            'grid_size': scan_dict["grid_size"],
            'obj_locs': point,          # MUST match the point in the text prompt
            'anchor_locs': point,
            'img_fts': torch.zeros(3, 224, 224),
            'img_masks': torch.LongTensor([0]).bool(),
            'output_gt': f"{lang_meta['obj_label']}, {obj_caption.split('.')[0].strip()}", # f"<|object_ref_start|>{obj_caption}<|object_ref_end|><|box_start|>({obb[0]},{obb[1]},{obb[2]}),({obb[4]},{obb[5]},{obb[6]}),({obb[3]})<|box_end|>",
            "obj_cap": True,
            "ds": "Scan2Cap",
            "regions_expected": torch.LongTensor([0]),
            "region_feats_expected_mask":torch.LongTensor([0]),
            "min_range": scan_dict["min_range"],
            "max_range": scan_dict["max_range"],
        })

        return self.check_output_and_fill_dummy(data_dict)
  
  
@DATASET_REGISTRY.register()
class GSScan2CapLoc(GSBase):
    instruction_pool = Leo_objcap_instruction_pool

    def __init__(self, cfg, split):
        super().__init__(cfg)
        self.infonce_loss = cfg.vision3d.use_infonce_loss
        self.scannet_base = cfg.data.gs_scan2cap.scannet_base
        self.num_points = cfg.data.gs_scan2cap.num_points
        self.max_obj_len = cfg.data.gs_scan2cap.max_obj_len
        self.max_caption_length = int(cfg.llm.max_out_len / LLAMA_TOKEN_SENT_RATIO)

        if split == 'train':
            self.split = 'train'
            self.pc_type = 'gt'
        else:
            self.split = 'val'
            self.pc_type = "pred" # getattr(cfg.data.gs_scan2cap, 'pc_type', 'gt')

        self.iou_threshold = getattr(cfg.data.gs_scan2cap, 'iou_thres', 0.5)

        logger.info(f"Loading GSScan2Cap {split}-set language")
        self.scan_ids, self.lang_data, self.corpus_cache = self.load_anno(cfg.data.gs_scan2cap.anno_dir)
        # scan_ids may be repeatitive
        logger.info(f"Finish loading GSScan2Cap {split}-set language, collected {len(self.scan_ids)} data")

        self.scan_data = {}

    def load_anno(self, anno_dir):
        scan_ids = []
        scan_caps = []
        corpus_cache = []
        anno_file = os.path.join(anno_dir, f'scanrefer_{self.split}_obb.json')
        json_data = pd.read_json(anno_file)
        
        for _, item in json_data.iterrows():
            scan_id = item['scene_id']
            if scan_id is None:
                continue
            obj_id = int(item['target_id'])
            bbox = item.get('obb (pos_x,_y,_z,angle_z,scale_x,_y,_z)')
            obj_label = item.get('instance_type')
            if bbox is None:
                bbox = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
            obj_loc = item.get('obj_loc')
            if obj_loc is None:
                obj_loc = [0.0, 0.0, 0.0]
            obj_name = item['instance_type']
            key = f'{scan_id}|{obj_id}|{obj_name}'
            if self.split != 'train' and key in corpus_cache:
                continue
            # only evaluate once per obj instance
            corpus_cache.append(key)
            cap = item['utterance']
            all_caps = self._split_sentence(
                sentence='. '.join(cap.split('. ')[1:]),
                max_length=self.max_caption_length,
                prefix=cap.split('. ')[0] + '. ',
            )
            #all_caps = [item["instance_type"]]
            for c in all_caps:
                scan_ids.append(item['scene_id'])
                scan_caps.append({
                    'obj_id': item['target_id'],
                    'caption': c,
                    "obj_label": obj_label,
                    'obj_loc': obj_loc,
                    'obb': bbox,
                })
        #breakpoint()
        return scan_ids, scan_caps, corpus_cache

    def __len__(self):
        return len(self.scan_ids)

    def __getitem__(self, index):
        scan_id = self.scan_ids[index]
        lang_meta = self.lang_data[index]
        obj_id = lang_meta['obj_id']
        obj_caption = lang_meta['caption']
        corpus_key = self.corpus_cache[index]
        # load pcds
        if scan_id not in self.scan_data:
            self.scan_data[scan_id] = self.load_gs_scene(scan_id, self.scannet_base)
        scan_dict = self.scan_data[scan_id]

        obb = np.array(lang_meta['obb'])
        #lang_meta['bbox'][:3] -= np.array(scan_dict["scene_center"])
        #lang_meta['bbox'][:3] /= (scan_dict["max_range"] + 1e-6)
        # Normalize position (center x, y, z) to [0, 1000]
        pos_range = scan_dict["max_range"] - scan_dict["min_range"]
        obb[:3] = ((obb[:3] - scan_dict["min_range"]) / pos_range) * 1000

        # Normalize yaw angle (index 3) independently if needed, e.g. from [-pi, pi]
        # obb[3] = ((obb[3] + np.pi) / (2 * np.pi)) * 1000

        # Scale values: just ratio relative to the scene size, no offset subtraction
        obb[4:] = (obb[4:] / pos_range) * 1000

        obb = obb.astype(np.int64)
        # The 3D point prompt: OBB centre, or a real surface gaussian of the object
        # (data.prompt_point: center|surface). NOTE this same point is used for
        # obj_locs/anchor_locs below — the text prompt and the visual query MUST
        # agree, otherwise the LLM is told one location and the 3D branch another.
        point = self._pick_prompt_point(scan_dict, obj_id, obb, scan_id)

        data_dict = self.get_prompts(
            instruction=f"Classify and describe in detail the object located at the given 3D point <|box_start|>({point[0]},{point[1]},{point[2]}),<|box_end|>.",
            json_structure=False,
            task="<|task:question|>"
        )
        data_dict.update({
            'source': "scannet",
            'scene_id': scan_id,
            'feat': scan_dict["feat"],
            'coord': scan_dict["coord"],
            'grid_size': scan_dict["grid_size"],
            'obj_locs': point,          # MUST match the point in the text prompt
            'anchor_locs': point,
            'img_fts': torch.zeros(3, 224, 224),
            'img_masks': torch.LongTensor([0]).bool(),
            'output_gt': f"{lang_meta['obj_label']}, {obj_caption}", # f"<|object_ref_start|>{obj_caption}<|object_ref_end|><|box_start|>({obb[0]},{obb[1]},{obb[2]}),({obb[4]},{obb[5]},{obb[6]}),({obb[3]})<|box_end|>",
            "obj_cap": True,
            "ds": "Scan2Cap",
            "regions_expected": torch.LongTensor([0]),
            "region_feats_expected_mask":torch.LongTensor([0]),
            "min_range": scan_dict["min_range"],
            "max_range": scan_dict["max_range"],
        })

        return self.check_output_and_fill_dummy(data_dict)


@DATASET_REGISTRY.register()
class GSSQA3D(GSBase):
    your_loc_pool = Your_location_pool
    location_phrase_pool = Location_instruction_pool
    situation_pool = Leo_situation_pool
    
    def __init__(self, cfg, split):
        super().__init__(cfg)
        self.infonce_loss = cfg.vision3d.use_infonce_loss
        self.split = split
        self.scannet_base = cfg.data.gs_sqa3d.scannet_base
        self.num_points = cfg.data.gs_sqa3d.num_points
        self.max_obj_len = cfg.data.gs_sqa3d.max_obj_len
        if split == 'train':
            self.pc_type = 'gt'
        else:
            self.pc_type = "pred" #getattr(cfg.data.gs_sqa3d, 'pc_type', 'gt')
        
        logger.info(f"Loading GSSQA3D {split}-set language")
        self.scan_ids, self.lang_data, self.align_matrices = self.load_anno(cfg.data.gs_sqa3d.anno_dir)
        # scan_ids may be repeatitive
        logger.info(f"Finish loading GSSQA3D {split}-set language, collected {len(self.scan_ids)} data")

        self.scan_data = {}

    def load_anno(self, anno_dir):
        scan_ids = []
        sqa_annos = []

        
        question_file = os.path.join(anno_dir, f'v1_balanced_questions_{self.split}_scannetv2.json')
        with open(question_file, 'r', encoding='utf-8') as f:
            question_data = json.load(f)['questions']
        question_map = {}
        for item in question_data:
            question_map[item['question_id']] = {
                's': [item['situation']] + item['alternative_situation'],   # list of str
                'q': item['question'],   # str
            }

        anno_file = os.path.join(anno_dir, f'v1_balanced_sqa_annotations_{self.split}_scannetv2.json')
        with open(anno_file, 'r', encoding='utf-8') as f:
            anno_data = json.load(f)['annotations']
        for item in anno_data:
            scan_ids.append(item['scene_id'])
            sqa_annos.append({
                's': question_map[item['question_id']]['s'],   # list of str
                'q': question_map[item['question_id']]['q'],   # str
                'a': [meta['answer'] for meta in item['answers']],   # list of str
                'pos': np.array(list(item['position'].values())),   # array (3,)
                'rot': np.array(list(item['rotation'].values())),   # array (4,)
            })

        align_matrices = torch.load(os.path.join(anno_dir, 'axisAlignment.pth'), weights_only=False)

        return scan_ids, sqa_annos, align_matrices
    
    def __len__(self):
        return len(self.scan_ids)

    def convert_person_view(self, sentence):
        # first-person view to second-person view
        forms = {'i': 'you', 'me': 'you', 'my': 'your', 'mine': 'yours', 'am': 'are'}
        def translate(word):
            if word.lower() in forms:
                return forms[word.lower()]
            return word
        result = ' '.join([translate(word) for word in nltk.wordpunct_tokenize(sentence)])
        return result.capitalize()

    def align_situation(self, pos, ori, scene_center, align_matrix, max_range):
        """
        We need to transform the location and orientation to align with pcd
        pos: [x, y, z]; ori: [_x, _y, _z, _w]
        """
        if isinstance(pos, dict):
            pos = [pos['x'], pos['y'], pos['z']]
        pos = np.array(pos)

        if isinstance(ori, dict):
            ori = [ori['_x'], ori['_y'], ori['_z'], ori['_w']]
        ori = np.array(ori)

        pos_new = pos.reshape(1, 3) @ align_matrix.T
        #pos_new -= np.array(scene_center)
        #pos_new /= (max_range + 1e-6)
        pos_new = pos_new.reshape(-1)
        ori_new=torch.zeros(4)
        ori_new[-1] = 1
        # ori = R.from_quat(ori).as_matrix()
        # ori_new = align_matrix @ ori
        # ori_new = -ori_new   # SQA3D annotation corresponds to the opposite orientation
        # ori_new = R.from_matrix(ori_new).as_quat()
        # ori_new = ori_new.reshape(-1)
        return np.round(pos_new,2), ori_new

    def __getitem__(self, index):
        scan_id = self.scan_ids[index]
        sqa_dict = self.lang_data[index]
        situation = sqa_dict['s']   # list of str
        question = sqa_dict['q']   # str
        answer_list = sqa_dict['a']   # list of str
        pos = sqa_dict['pos']   # array, (3,)
        rot = sqa_dict['rot']   # array, (4,)

        # load pcds
        if scan_id not in self.scan_data:
            self.scan_data[scan_id] = self.load_gs_scene(scan_id, self.scannet_base)

        scan_dict=self.scan_data[scan_id]

        # align situation with pcd
        pos_aligned, rot_aligned = self.align_situation(
            pos, rot, scan_dict['scene_center'], self.align_matrices[scan_id], scan_dict['max_range']
        )

        (pos_aligned, rot_aligned) = self.preprocess_pcd_scene_strategy(pos_aligned, return_anchor=False, situation=(pos_aligned, rot_aligned))

        if self.split == 'train':
            # augmentation for train
            situation = random.choice(situation)
        else:
            # fix for eval
            situation = situation[0]

        question_type = get_sqa_question_type(question)

        data_dict = self.get_prompts(
            instruction="Answer the question: "+self.convert_person_view(question),
            situation = random.choice(self.situation_pool) + ' ' + self.convert_person_view(situation),
            location_phrase=f"Your exact location is at {pos_aligned}.", 
            task="<|task:question|>",
            json_structure=self.json_structure,
        )
        
        data_dict['output_gt'] = random.choice(answer_list) if self.split == 'train' else answer_list
        data_dict.update({
            'source': 'scannet',
            'scene_id': scan_id,
            'feat': scan_dict["feat"],
            'coord': scan_dict["coord"],
            'grid_size': scan_dict["grid_size"],
            'obj_locs': np.array([-100, -100, -100]),
            'situation': situation,
            'anchor_locs': np.array([-100, -100, -100]),
            'anchor_orientation': rot_aligned,#torch.from_numpy(rot_aligned).float(),
            'img_fts': torch.zeros(3, 224, 224),
            'img_masks': torch.LongTensor([0]).bool(),
            'sqa_type': question_type,
            "obj_cap": False,
            "ds": "SQA3d",
            "regions_expected": torch.LongTensor([0]),
            "region_feats_expected_mask":torch.LongTensor([0]),
            "min_range": scan_dict["min_range"],
            "max_range": scan_dict["max_range"],
        })

        return self.check_output_and_fill_dummy(data_dict)

@DATASET_REGISTRY.register()
class GSScanQA(GSBase):
    location_phrase_pool = Location_instruction_pool
    def __init__(self, cfg, split):
        super().__init__(cfg)
        self.infonce_loss = cfg.vision3d.use_infonce_loss
        self.scannet_base = cfg.data.gs_scanqa.scannet_base
        self.num_points = cfg.data.gs_scanqa.num_points
        self.max_obj_len = cfg.data.gs_scanqa.max_obj_len

        if split == 'train':
            self.split = 'train'
            self.pc_type = 'gt'
        else:
            self.split = 'val'
            self.pc_type = "pred" #getattr(cfg.data.gs_scanqa, 'pc_type', 'gt')

        logger.info(f"Loading GSScanQA {split}-set language")
        self.scan_ids, self.lang_data = self.load_anno(cfg.data.gs_scanqa.anno_dir)
        # scan_ids may be repeatitive
        logger.info(f"Finish loading GSScanQA {split}-set language, collected {len(self.scan_ids)} data")

        self.scan_data = {}

    def load_anno(self, anno_dir):
        scan_ids = []
        scan_qa_pairs = []
        scan_insts = []
        anno_file = os.path.join(anno_dir, f'ScanQA_v1.0_{self.split}.json')
        with open(anno_file, 'r', encoding='utf-8') as f:
            json_data = json.load(f)

        for item in json_data:
            scan_ids.append(item['scene_id'])
            scan_qa_pairs.append({
                'q': item['question'],   # str
                'a': [#f'<tool_call>{", ".join(item["object_names"])}</tool_call>' +
                      s.strip() 
                      for s in item['answers']],   # list of str
            })

        return scan_ids, scan_qa_pairs

    def __len__(self):
        return len(self.scan_ids)

    def __getitem__(self, index):
        scan_id = self.scan_ids[index]
        qa_dict = self.lang_data[index]
        question = qa_dict['q']   # str
        answer_list = qa_dict['a']   # list of str

        # load pcds
        if scan_id not in self.scan_data:
            self.scan_data[scan_id] = self.load_gs_scene(scan_id, self.scannet_base)

        scan_dict = self.scan_data[scan_id]
            
        # anchor_locs = self.preprocess_pcd_scene_strategy(obj_loc, return_anchor=True)
        data_dict = self.get_prompts(
            instruction=f"Answer the question: {question}", task="<|task:question|>", json_structure=False,
        )
        
        data_dict['output_gt'] = random.choice(answer_list) if self.split == 'train' else answer_list
        data_dict.update({
            'source': "scannet",
            'scene_id': scan_id,
            'feat': scan_dict["feat"],
            'coord': scan_dict["coord"],
            'grid_size': scan_dict["grid_size"],
            'obj_locs': np.array([-100, -100, -100]),
            'anchor_locs': np.array([-100, -100, -100]),
            'img_fts': torch.zeros(3, 224, 224),
            'img_masks': torch.LongTensor([0]).bool(),
            "obj_cap": False,
            "ds": "ScanQA",
            "regions_expected": torch.LongTensor([0]),
            "region_feats_expected_mask":torch.LongTensor([0]),
            "min_range": scan_dict["min_range"],
            "max_range": scan_dict["max_range"],
        })

        return self.check_output_and_fill_dummy(data_dict)
    
@DATASET_REGISTRY.register()
class GSClassificationScanNet(GSBase):
    location_phrase_pool = Location_instruction_pool
    def __init__(self, cfg, split):
        super().__init__(cfg)
        self.infonce_loss = cfg.vision3d.use_infonce_loss
        self.scannet_base = cfg.data.gs_classification.scannet_base
        self.num_points = cfg.data.gs_classification.num_points
        self.max_obj_len = cfg.data.gs_classification.max_obj_len

        if split == 'train':
            self.split = 'train'
            self.pc_type = 'gt'
        else:
            self.split = 'val'
            self.pc_type = "pred" #getattr(cfg.data.gs_scanqa, 'pc_type', 'gt')

        logger.info(f"Loading GSClassificationScanNet {split}-set language")
        self.scan_ids, self.lang_data = self.load_anno(cfg.data.gs_classification.anno_dir)
        # scan_ids may be repeatitive
        logger.info(f"Finish loading GSClassificationScanNet {split}-set language, collected {len(self.scan_ids)} data")

        self.scan_data = {}
        _ad = cfg.data.gs_classification.anno_dir   # repo data_prep/ (see configs/tune3d/*.yaml)
        self.mask_in_bbox = np.load(os.path.join(_ad, f"scannet_obbs_{self.split}_pos_mask.npy"))
        self.mask_instance_id = np.load(os.path.join(_ad, f"scannet_obbs_{self.split}_instance_ids.npy"))

    def load_anno(self, anno_dir):
        scan_ids = []
        scan_qa_pairs = []
        scan_insts = []
        anno_file = os.path.join(anno_dir, f'scannet_obbs_{self.split}.csv')
        json_data = pd.read_json(anno_file, lines=True)

        for _, item in json_data.iterrows():
            scan_ids.append(item['scene_id'])
            scan_qa_pairs.append({
                'obb': item["obb (pos_x,_y,_z,angle_z,scale_x,_y,_z)"],   # str
                'label': item["label"],   # list of str
                # id in the same space as instance.npy — needed for the surface
                # point prompt (data.prompt_point='surface')
                'obj_id': int(item["instance_id"]),
            })

        return scan_ids, scan_qa_pairs

    def __len__(self):
        return len(self.scan_ids)

    def __getitem__(self, index):
        scan_id = self.scan_ids[index]
        qa_dict = self.lang_data[index]
        
         # load pcds
        if scan_id not in self.scan_data:
            self.scan_data[scan_id] = self.load_gs_scene(scan_id, self.scannet_base)

        scan_dict = self.scan_data[scan_id]
            
    

        obb = np.array(qa_dict['obb'])
        #qa_dict['obb'][:3] -= np.array(scan_dict["scene_center"])
        #qa_dict['obb'][:3] /= (scan_dict["max_range"] + 1e-6)
        pos_range = scan_dict["max_range"] - scan_dict["min_range"]
        obb[:3] = ((obb[:3] - scan_dict["min_range"]) / pos_range) * 1000

        # Normalize yaw angle (index 3) independently if needed, e.g. from [-pi, pi]
        # obb[3] = ((obb[3] + np.pi) / (2 * np.pi)) * 1000

        # Scale values: just ratio relative to the scene size, no offset subtraction
        obb[4:] = (obb[4:] / pos_range) * 1000

        obb = obb.astype(np.int64)

        # The 3D point prompt: a gaussian that actually lies ON the object
        # (data.prompt_point: center|surface). NOTE this same point is used for
        # obj_locs/anchor_locs below — the text prompt and the visual query MUST
        # agree, otherwise the LLM is told one location and the 3D branch another.
        point = self._pick_prompt_point(scan_dict, qa_dict['obj_id'], obb, scan_id)

        data_dict = self.get_prompts(
            instruction=f"Classify the object located at the given 3D point <|box_start|>({point[0]},{point[1]},{point[2]}),<|box_end|>.",
            json_structure=False,
            task="<|task:question|>"
        )

        data_dict.update({
            'source': "scannet",
            'scene_id': scan_id,
            'feat': scan_dict["feat"],
            'coord': scan_dict["coord"],
            'grid_size': scan_dict["grid_size"],
            'obj_locs': point,          # MUST match the point in the text prompt
            'anchor_locs': point,
            'img_fts': torch.zeros(3, 224, 224),
            'img_masks': torch.LongTensor([0]).bool(),
            'output_gt': f"{qa_dict['label']}", #f"<|object_ref_start|>{qa_dict['label']}<|object_ref_end|><|box_start|>({obb[0]},{obb[1]},{obb[2]}),({obb[4]},{obb[5]},{obb[6]}),({obb[3]})<|box_end|>",
            "obj_cap": False,
            "ds": "GSClassificationScanNet",
            "regions_expected":torch.LongTensor([0]),
            "region_feats_expected_mask": torch.LongTensor([0]),
            "min_range": scan_dict["min_range"],
            "max_range": scan_dict["max_range"],
        })

        return self.check_output_and_fill_dummy(data_dict)


@DATASET_REGISTRY.register()
class GSNr3D(GSScan2Cap):
    instruction_pool = Leo_objcap_instruction_pool

    def __init__(self, cfg, split):
        super(GSScan2Cap, self).__init__(cfg)
        self.infonce_loss = cfg.vision3d.use_infonce_loss
        self.scannet_base = cfg.data.gs_nr3d.scannet_base
        self.num_points = cfg.data.gs_nr3d.num_points
        self.max_obj_len = cfg.data.gs_nr3d.max_obj_len
        self.max_caption_length = int(cfg.llm.max_out_len / LLAMA_TOKEN_SENT_RATIO)

        if split == 'train':
            self.split = 'train'
            self.pc_type = 'gt'
        else:
            self.split = 'val'
            self.pc_type = 'pred'
            #self.pc_type = getattr(cfg.data.nr3d, 'pc_type', 'gt')

        self.iou_threshold = getattr(cfg.data.gs_nr3d, 'iou_thres', 0.5)

        logger.info(f"Loading GSNr3D {split}-set language")
        self.scan_ids, self.lang_data, self.corpus_cache = self.load_anno(cfg.data.gs_nr3d.anno_dir)
        # scan_ids may be repeatitive
        logger.info(f"Finish loading GSNr3D {split}-set language, collected {len(self.scan_ids)} data")

        self.scan_data = {}

    def load_anno(self, anno_dir):
        scan_ids = []
        scan_caps = []
        corpus_cache = []
        anno_file = os.path.join(anno_dir, f'nr3d_{self.split}.json')
        json_data = pd.read_json(anno_file)
        
        for _, item in json_data.iterrows():
            
            scan_id = item['scene_id']
            obj_id = int(item['object_id'])
            obb = item['obb (pos_x,_y,_z,angle_z,scale_x,_y,_z)']
            obj_loc = item['obj_loc']
            obj_name = item['object_name']
            key = f'{scan_id}|{obj_id}|{obj_name}'
            if self.split != 'train' and key in corpus_cache:
                continue
            # only evaluate once per obj instance
            corpus_cache.append(key)
            cap = item['description']
            all_caps = self._split_sentence(
                sentence='. '.join(cap.split('. ')[1:]),
                max_length=self.max_caption_length,
                prefix=cap.split('. ')[0] + '. ',
            )
            #all_caps = [obj_name]
            for c in all_caps:
                scan_ids.append(item['scene_id'])
                scan_caps.append({
                    'obj_id': item['object_id'],
                    'caption': c,
                    'obj_loc': obj_loc,
                    "obj_label": obj_name,
                    'obb': obb,
                })

        return scan_ids, scan_caps, corpus_cache
    
    
@DATASET_REGISTRY.register()
class GSNr3DLoc(GSScan2CapLoc):
    instruction_pool = Leo_objcap_instruction_pool

    def __init__(self, cfg, split):
        super(GSScan2CapLoc, self).__init__(cfg)
        self.infonce_loss = cfg.vision3d.use_infonce_loss
        self.scannet_base = cfg.data.gs_nr3d.scannet_base
        self.num_points = cfg.data.gs_nr3d.num_points
        self.max_obj_len = cfg.data.gs_nr3d.max_obj_len
        self.max_caption_length = int(cfg.llm.max_out_len / LLAMA_TOKEN_SENT_RATIO)

        if split == 'train':
            self.split = 'train'
            self.pc_type = 'gt'
        else:
            self.split = 'val'
            self.pc_type = 'pred'
            #self.pc_type = getattr(cfg.data.nr3d, 'pc_type', 'gt')

        self.iou_threshold = getattr(cfg.data.gs_nr3d, 'iou_thres', 0.5)

        logger.info(f"Loading GSNr3D {split}-set language")
        self.scan_ids, self.lang_data, self.corpus_cache = self.load_anno(cfg.data.gs_nr3d.anno_dir)
        # scan_ids may be repeatitive
        logger.info(f"Finish loading GSNr3D {split}-set language, collected {len(self.scan_ids)} data")

        self.scan_data = {}

    def load_anno(self, anno_dir):
        scan_ids = []
        scan_caps = []
        corpus_cache = []
        anno_file = os.path.join(anno_dir, f'nr3d_{self.split}.json')
        json_data = pd.read_json(anno_file)
        
        for _, item in json_data.iterrows():
            
            scan_id = item['scene_id']
            obj_id = int(item['object_id'])
            obb = item['obb (pos_x,_y,_z,angle_z,scale_x,_y,_z)']
            obj_loc = item['obj_loc']
            obj_name = item['object_name']
            key = f'{scan_id}|{obj_id}|{obj_name}'
            if self.split != 'train' and key in corpus_cache:
                continue
            # only evaluate once per obj instance
            corpus_cache.append(key)
            cap = item['description']
            all_caps = self._split_sentence(
                sentence='. '.join(cap.split('. ')[1:]),
                max_length=self.max_caption_length,
                prefix=cap.split('. ')[0] + '. ',
            )
            #all_caps = [obj_name]
            for c in all_caps:
                scan_ids.append(item['scene_id'])
                scan_caps.append({
                    'obj_id': item['object_id'],
                    'caption': c,
                    'obj_loc': obj_loc,
                    "obj_label": obj_name,
                    'obb': obb,
                })

        return scan_ids, scan_caps, corpus_cache
    
    
    


@DATASET_REGISTRY.register()
class GSSceneCap3DLLM(GSBase):
    scene_cap_pool = Leo_scenecap_instruction_pool
    def __init__(self, cfg, split):
        super().__init__(cfg)
        self.infonce_loss = cfg.vision3d.use_infonce_loss
        self.scannet_base = cfg.data.gs_scene_cap_3dllm.scannet_base
        self.num_points = cfg.data.gs_scene_cap_3dllm.num_points
        self.max_obj_len = cfg.data.gs_scene_cap_3dllm.max_obj_len
        self.max_caption_length = int(cfg.llm.max_out_len / LLAMA_TOKEN_SENT_RATIO)

        if split == 'train':
            self.split = 'train'
            self.pc_type = 'gt'
        else:
            self.split = 'val'
            self.pc_type = 'gt'
            #self.pc_type = getattr(cfg.data.scene_cap_3dllm, 'pc_type', 'gt')

        logger.info(f"Loading GSSceneCap3DLLM {split}-set language")
        self.scan_ids, self.lang_data = self.load_anno(cfg.data.gs_scene_cap_3dllm.anno_dir)
        # scan_ids may be repeatitive
        logger.info(f"Finish loading GSSceneCap3DLLM {split}-set language, collected {len(self.scan_ids)} data")

        self.scan_data = {}

    def load_anno(self, anno_dir):
        scan_ids = []
        scan_caps = []
        anno_file = os.path.join(anno_dir, f'3d_llm_scene_description_{self.split}.json')
        with open(anno_file, 'r') as f:
            json_data = json.load(f)
        for item in json_data:
            cap = item['answers'][0]
            all_caps = self._split_sentence(
                sentence='. '.join(cap.split('. ')[1:]),
                max_length=self.max_caption_length,
                prefix=cap.split('. ')[0] + '. ',
            )
            for c in all_caps:
                scan_caps.append(c)
                scan_ids.append(item['scene_id'])
            #scan_caps.append(cap)
            #scan_ids.append(item['scene_id']) 
        return scan_ids, scan_caps

    def __len__(self):
        return len(self.scan_ids)

    def __getitem__(self, index):
        scan_id = self.scan_ids[index]
        caption = self.lang_data[index]
        
        if scan_id not in self.scan_data:
            self.scan_data[scan_id] = self.load_gs_scene(scan_id, self.scannet_base)

        scan_dict = self.scan_data[scan_id]
        data_dict = self.get_prompts(
            instruction="Describe the scene.", task="<|task:question|>", json_structure=self.json_structure,
        )   
       
        data_dict.update({
            'source': "scannet",
            'scene_id': scan_id,
            'feat': scan_dict["feat"],
            'coord': scan_dict["coord"],
            'grid_size': scan_dict["grid_size"],
            'obj_locs': np.array([-100, -100, -100]),
            'anchor_locs': np.array([-100, -100, -100]),
            'img_fts': torch.zeros(3, 224, 224),
            'img_masks': torch.LongTensor([0]).bool(),
            'output_gt': Answer_template_fillable.format(answer=caption, answer_id=1) if self.json_structure else caption,
            "obj_cap": False,
            "ds": "SceneCap3DLLM",
            "regions_expected": torch.LongTensor([0]),
            "region_feats_expected_mask":torch.LongTensor([0]),
            "min_range": scan_dict["min_range"],
            "max_range": scan_dict["max_range"],
        })
        return self.check_output_and_fill_dummy(data_dict)


@DATASET_REGISTRY.register()
class GSPlan3DLLM(GSBase):
    location_phrase_pool = Location_instruction_pool
    obj_pool = Obj_pool
    def __init__(self, cfg, split):
        super().__init__(cfg)
        self.infonce_loss = cfg.vision3d.use_infonce_loss
        self.scannet_base = cfg.data.gs_plan_3dllm.scannet_base
        self.num_points = cfg.data.gs_plan_3dllm.num_points
        self.max_obj_len = cfg.data.gs_plan_3dllm.max_obj_len

        if split == 'train':
            self.split = 'train'
            self.pc_type = 'gt'
        else:
            self.split = 'val'
            self.pc_type = 'gt'
            #self.pc_type = getattr(cfg.data.plan_3dllm, 'pc_type', 'gt')

        logger.info(f"Loading LeoPlan3DLLM {split}-set language")
        self.scan_ids, self.lang_data = self.load_anno(cfg.data.gs_plan_3dllm.anno_dir)
        # scan_ids may be repeatitive
        logger.info(f"Finish loading LeoPlan3DLLM {split}-set language, collected {len(self.scan_ids)} data")

        self.scan_data = {}

    def load_anno(self, anno_dir):
        scan_ids = []
        lang_data = []
        anno_file = os.path.join(anno_dir, f'3d_llm_embodied_planning_filtered_{self.split}.json')
        with open(anno_file, 'r') as f:
            json_data = json.load(f)
        for item in json_data:
            scan_ids.append(item['scene_id'])
            lang_data.append({
                'goal': item['question'].lstrip('### human: '),
                'plan': item['answers'][0],
            })

        return scan_ids, lang_data

    def __len__(self):
        return len(self.scan_ids)

    def __getitem__(self, index):
        scan_id = self.scan_ids[index]
        goal_plan_pair = self.lang_data[index]
        goal = goal_plan_pair['goal']
        plan = goal_plan_pair['plan'] 
       

        if scan_id not in self.scan_data:
            self.scan_data[scan_id] = self.load_gs_scene(scan_id, self.scannet_base)

        scan_dict = self.scan_data[scan_id]
        data_dict = self.get_prompts(
            instruction="Answer the following question: "+goal, task="<|task:question|>", json_structure=self.json_structure,
        )  
       
        data_dict.update({
            'source': "scannet",
            'scene_id': scan_id,
            'feat': scan_dict["feat"],
            'coord': scan_dict["coord"],
            'grid_size': scan_dict["grid_size"],
            'obj_locs': np.array([-100, -100, -100]),
            'anchor_locs': np.array([-100, -100, -100]),
            'img_fts': torch.zeros(3, 224, 224),
            'img_masks': torch.LongTensor([0]).bool(),
            'output_gt': Answer_template_fillable.format(answer=plan, answer_id=1) if self.json_structure else plan,
            "obj_cap": False,
            "ds": "GSPlan3DLLM",
            "regions_expected": torch.LongTensor([0]),
            "region_feats_expected_mask":torch.LongTensor([0]),
            "min_range": scan_dict["min_range"],
            "max_range": scan_dict["max_range"],
        })
        return self.check_output_and_fill_dummy(data_dict)


@DATASET_REGISTRY.register()
class GSDialog3DLLM(GSBase):
    location_phrase_pool = Location_instruction_pool
    obj_pool = Obj_pool
    def __init__(self, cfg, split):
        super().__init__(cfg)
        self.infonce_loss = cfg.vision3d.use_infonce_loss
        self.scannet_base = cfg.data.gs_dialog_3dllm.scannet_base
        self.num_points = cfg.data.gs_dialog_3dllm.num_points
        self.max_obj_len = cfg.data.gs_dialog_3dllm.max_obj_len

        if split == 'train':
            self.split = 'train'
            self.pc_type = 'gt'
        else:
            self.split = 'val'
            self.pc_type = getattr(cfg.data.gs_dialog_3dllm, 'pc_type', 'gt')

        logger.info(f"Loading LeoDialog3DLLM {split}-set language")
        self.scan_ids, self.lang_data = self.load_anno(cfg.data.gs_dialog_3dllm.anno_dir)
        # scan_ids may be repeatitive
        logger.info(f"Finish loading LeoDialog3DLLM {split}-set language, collected {len(self.scan_ids)} data")

        self.scan_data = {}

    def load_anno(self, anno_dir):
        scan_ids = []
        lang_data = []
        anno_file = os.path.join(anno_dir, f'3d_llm_embodied_dialogue_filtered_{self.split}.json')
        with open(anno_file, 'r') as f:
            json_data = json.load(f)
        for item in json_data:
            scan_ids.append(item['scene_id'])
            history = item['question']
            history = history.replace('### human:', '</s>USER:')
            history = history.replace('### assistant:', 'ASSISTANT:')
            history = history.lstrip('</s>')
            lang_data.append({
                'history': history,
                'response': item['answers'][0],
            })

        return scan_ids, lang_data

    def __len__(self):
        return len(self.scan_ids)

    def __getitem__(self, index):
        scan_id = self.scan_ids[index]
        dialog_pair = self.lang_data[index]
        history = dialog_pair['history']
        response = dialog_pair['response']

        
        if scan_id not in self.scan_data:
            self.scan_data[scan_id] = self.load_gs_scene(scan_id, self.scannet_base)

        scan_dict = self.scan_data[scan_id]
        data_dict = self.get_prompts(
            task="<|task:question|>", json_structure=self.json_structure,
            instruction="Give your answer to this dialogue: "+history
        )  
       
        data_dict.update({
            'source': "scannet",
            'scene_id': scan_id,
            'feat': scan_dict["feat"],
            'coord': scan_dict["coord"],
            'grid_size': scan_dict["grid_size"],
            'obj_locs': np.array([-100, -100, -100]),
            'anchor_locs': np.array([-100, -100, -100]),
            'img_fts': torch.zeros(3, 224, 224),
            'img_masks': torch.LongTensor([0]).bool(),
            'output_gt': Answer_template_fillable.format(answer=response, answer_id=1) if self.json_structure else response,
            "obj_cap": False,
            "ds": "GSDialog3DLLM",
            "regions_expected": torch.LongTensor([0]),
            "region_feats_expected_mask":torch.LongTensor([0]),
            "min_range": scan_dict["min_range"],
            "max_range": scan_dict["max_range"],
        })
        return self.check_output_and_fill_dummy(data_dict)
import pandas as pd    
    
    

    
    

    
import re

@DATASET_REGISTRY.register()
class GSMix(Dataset):
    mapping = {
        "gs_scan2cap": GSScan2Cap,
        "gs_scan2caploc": GSScan2CapLoc,
        "gs_scanqa": GSScanQA,
        "gs_sqa3d": GSSQA3D,
        "gs_nr3d": GSNr3D,
        "gs_nr3dloc": GSNr3DLoc,
        "gs_scene_cap_3dllm": GSSceneCap3DLLM,
        "gs_plan_3dllm": GSPlan3DLLM,
        "gs_dialog_3dllm": GSDialog3DLLM,
        "gs_classification": GSClassificationScanNet,
    }

    def __init__(self, cfg, split):
        self.datasets = []
        self.ratio = cfg.task.leomix.ratio
        logger.info(f"GSMix about to load: {cfg.task.leomix.mix}")
        for dataset in cfg.task.leomix.mix:
            self.datasets.append(self.mapping[dataset](cfg, split))

        if type(self.ratio) == int or type(self.ratio) == float:
            self.index_range = list(np.cumsum([int(len(d)*self.ratio) for d in self.datasets]))
        else:
            self.index_range = list(np.cumsum([int(len(d)*self.ratio[i]) for i, d in enumerate(self.datasets)]))
        self.index_range = [0] + self.index_range
        logger.info(f"Indices of GSMix datasets: {self.index_range}")

    def __len__(self):
        return self.index_range[-1]

    @staticmethod
    def streamline_output(data_dict):
        new_data_dict = {}
        for key in GSMIX_REQUIRED_KEYS:
            if key not in data_dict:
                raise ValueError(f"Key {key} is missing in GSMix data_dict")
            else:
                new_data_dict[key] = data_dict[key]
        return new_data_dict

    def __getitem__(self, index):
        for i in range(len(self.index_range)-1):
            if self.index_range[i] <= index < self.index_range[i+1]:
                data_dict = self.datasets[i][index-self.index_range[i]]
                break

        return self.streamline_output(data_dict)
