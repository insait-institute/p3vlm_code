import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer
from sentence_transformers.util import pytorch_cos_sim

from evaluator.build import EVALUATOR_REGISTRY
from evaluator.ngram_metrics.bleu.bleu import Bleu
from evaluator.ngram_metrics.cider.cider import Cider
from evaluator.ngram_metrics.meteor.meteor import Meteor
from evaluator.ngram_metrics.rouge.rouge import Rouge

import json
import re


def extract_answers(s):
    """
    Extract all answers from a string containing blocks like either:

    Format 1:
    {
        "Answer": {
            "answer": "<str>"
        },
        "Answer Id": "<int>"
    }

    Format 2:
    {
        "answer": "<str>",
        "answer_id": <int>
    }

    Returns:
        List[str] of extracted answer strings.
    """
    answers = []

    pattern = r'\{[^{}]*"(?:Answer|answer)"[^{}]*\}'

    matches = re.findall(pattern, s, re.DOTALL)
    if not matches:
        return [""]

    for match in matches:
        try:
            parsed = json.loads(match)
        except json.JSONDecodeError:
            try:
                parsed = json.loads('{' + match + '}')
            except json.JSONDecodeError:
                answers.append("")
                continue

        if "Answer" in parsed and isinstance(parsed["Answer"], dict):
            ans = parsed["Answer"].get("answer", "")
            answers.append(ans.strip() if isinstance(ans, str) else "")
        elif "answer" in parsed:
            ans = parsed.get("answer", "")
            answers.append(ans.strip() if isinstance(ans, str) else "")
        else:
            answers.append("")

    if not answers:
        return [""]

    return answers


def split_class_and_caption(text, ds):
    """
    Split a string of the format "<class>,<caption>" into (class, caption).
    If the format is not matched, returns ("", text) as a fallback.

    Args:
        text (str): Input string in "<class>,<caption>" format.

    Returns:
        Tuple[str, str]: (class_label, caption)
    """
    if not text:
        return "", ""
    if ds == "SceneCap3DLLM":
        return "", text.strip()
    parts = text.split(",", 1)
    if len(parts) == 2:
        return parts[0].strip(), parts[1].strip()
    # Fallback: no class found, treat entire string as caption
    return "", text.strip()


@EVALUATOR_REGISTRY.register()
class CaptionEvaluator():
    def __init__(self, cfg, task_name):
        self.task_name = task_name

        self.cider_scorer = Cider()
        self.bleu_scorer = Bleu()
        self.meteor_scorer = Meteor()
        self.rouge_scorer = Rouge()

        self.best_result = -np.inf

        self.save_dir = Path(cfg.exp_dir) / 'eval_results' / task_name
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.json_structure = cfg.json_structure
        self.corpus_path = cfg.data.scan2cap.corpus if self.task_name.lower() == 'scan2cap' else None
        self.sentence_model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2', cache_folder='all-MiniLM-L6-v2')

        self.reset()

    def reset(self):
        self.eval_dict = {
            'target_metric': [], 'sentence_sim': [],
            'cider': 0, 'bleu': 0, 'meteor': 0, 'rouge': 0,
            'class_acc': [],
        }
        self.total_count = 0
        self.save_results = []
        self.init_corpus()

    def init_corpus(self):
        if self.task_name.lower() == 'scan2cap':
            with open(self.corpus_path, 'r') as f:
                self.gt_sentence_mp = json.load(f)
            self.pred_sentence_mp = {}
        else:
            self.gt_sentence_mp = []
            self.pred_sentence_mp = []

    def batch_metrics(self, data_dict):
        metrics = {}

        if self.json_structure:
            raw_gt = [extract_answers(i)[0] for i in data_dict['output_gt']]
            raw_pred = [extract_answers(i)[0] for i in data_dict['output_txt']]
        else:
            raw_gt = [g.replace("<|object_ref_start|>", "").replace("<|object_ref_end|>", ",") for g in data_dict['output_gt']]
            raw_pred = [g.replace("<|object_ref_start|>", "").replace("<|object_ref_end|>", ",") for g in data_dict['output_txt']]

        # Split into class labels and captions
        gt_classes, output_gt = zip(*[split_class_and_caption(t, ds) for t, ds in zip(raw_gt,data_dict["ds"])])
        pred_classes, output_pred = zip(*[split_class_and_caption(t, ds) for t, ds in zip(raw_pred,data_dict["ds"])])

        gt_classes = list(gt_classes) 
        output_gt = list(output_gt)
        pred_classes = list(pred_classes)
        output_pred = list(output_pred)

        batch_size = len(output_gt)

        # Class accuracy: simple exact string match (case-insensitive)
        class_correct = [
            1 if gt.lower() == pred.lower() else 0
            for gt, pred in zip(gt_classes, pred_classes)
        ]
        metrics['class_acc'] = sum(class_correct) / batch_size if batch_size > 0 else 0.0

        # IoU flags
        if 'iou_flag' in data_dict:
            iou_flags = data_dict['iou_flag']
        else:
            iou_flags = [True] * batch_size

        if self.task_name.lower() == 'scan2cap':
            for i in range(batch_size):
                corpus_key = data_dict['corpus_key'][i]
                if iou_flags[i]:
                    self.pred_sentence_mp[corpus_key] = [('sos ' + output_pred[i] + ' eos').replace('. ', ' . ')]
                else:
                    output_pred[i] = ""
                    self.pred_sentence_mp[corpus_key] = ["sos eos"]
        else:
            for i in range(batch_size):
                if iou_flags[i]:
                    self.pred_sentence_mp.append([output_pred[i]])
                else:
                    output_pred[i] = ""
                    self.pred_sentence_mp.append([""])
                self.gt_sentence_mp.append([output_gt[i]])

        # Sentence similarity (on captions only)
        embed_pred = self.sentence_model.encode(output_pred, convert_to_tensor=True)
        embed_gt = self.sentence_model.encode(output_gt, convert_to_tensor=True)
        sims = pytorch_cos_sim(embed_pred, embed_gt).diag()

        metrics['total_count'] = batch_size
        metrics['sentence_sim'] = sims.mean().item()

        metrics['target_metric'] = metrics['class_acc'] if data_dict["ds"][0] != "SceneCap3DLLM" else metrics['sentence_sim']

        return metrics, gt_classes, pred_classes, output_gt, output_pred

    def update(self, data_dict):
        metrics, gt_classes, pred_classes, output_gt, output_pred = self.batch_metrics(data_dict)
        batch_size = metrics['total_count']
        self.total_count += batch_size
            
        for i in range(batch_size):
            base_save = {
                'source': data_dict['source'][i],
                'scene_id': data_dict['scene_id'][i],
                'anchor': data_dict['anchor_locs'][i].tolist(),
                'instruction': data_dict.get('prompt_after_obj_start', data_dict.get('prompt', [None]))[i],
                'gt_class': gt_classes[i],
                'pred_class': pred_classes[i],
                'class_correct': gt_classes[i].lower() == pred_classes[i].lower(),
                'response_gt': output_gt[i],
                'response_pred': output_pred[i],
            }
            if 'iou_flag' in data_dict:
                base_save['iou_flag'] = data_dict['iou_flag'][i].item()
            self.save_results.append(base_save)

        for key in self.eval_dict.keys():
            if key not in ['cider', 'bleu', 'meteor', 'rouge']:
                self.eval_dict[key].append(metrics[key] * batch_size)

    def record(self, split, is_main_process):
        # N-gram metrics on captions only
        if self.task_name.lower() == 'scan2cap':
            self.gt_sentence_mp = {k: self.gt_sentence_mp[k] for k in self.pred_sentence_mp.keys()}
        else:
            self.gt_sentence_mp = {k: v for k, v in enumerate(self.gt_sentence_mp)}
            self.pred_sentence_mp = {k: v for k, v in enumerate(self.pred_sentence_mp)}

        self.eval_dict['cider'] = self.cider_scorer.compute_score(self.gt_sentence_mp, self.pred_sentence_mp)[0]
        self.eval_dict['bleu'] = self.bleu_scorer.compute_score(self.gt_sentence_mp, self.pred_sentence_mp)[0][-1]
        self.eval_dict['meteor'] = self.meteor_scorer.compute_score(self.gt_sentence_mp, self.pred_sentence_mp)[0]
        self.eval_dict['rouge'] = self.rouge_scorer.compute_score(self.gt_sentence_mp, self.pred_sentence_mp)[0]

        # Aggregate running metrics
        for k, v in self.eval_dict.items():
            if k not in ['cider', 'bleu', 'meteor', 'rouge']:
                self.eval_dict[k] = sum(v) / self.total_count

        if self.eval_dict['target_metric'] > self.best_result:
            is_best = True
            self.best_result = self.eval_dict['target_metric']
        else:
            is_best = False

        if (is_best or split == 'test') and is_main_process:
            with open(str(self.save_dir / 'results.json'), 'w') as f:
                json.dump(self.save_results, f, indent=2)

        return is_best, self.eval_dict