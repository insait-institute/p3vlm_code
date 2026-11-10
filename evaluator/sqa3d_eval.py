import json
from pathlib import Path

import numpy as np

from data.data_utils import clean_answer
from evaluator.build import EVALUATOR_REGISTRY
from evaluator.ngram_metrics.bleu.bleu import Bleu
from evaluator.ngram_metrics.cider.cider import Cider
from evaluator.ngram_metrics.meteor.meteor import Meteor
from evaluator.ngram_metrics.rouge.rouge import Rouge

import json
import re

import re
import json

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

    # Regex to match any JSON object (simple or nested)
    pattern = r'\{[^{}]*"(?:Answer|answer)"[^{}]*\}'

    matches = re.findall(pattern, s, re.DOTALL)
    if not matches:
        return [""]

    for match in matches:
        # Try parsing the JSON safely
        try:
            parsed = json.loads(match)
        except json.JSONDecodeError:
            # Try wrapping in {} if needed
            try:
                parsed = json.loads('{' + match + '}')
            except json.JSONDecodeError:
                answers.append("")
                continue

        # Format 1: nested "Answer"
        if "Answer" in parsed and isinstance(parsed["Answer"], dict):
            ans = parsed["Answer"].get("answer", "")
            answers.append(ans.strip() if isinstance(ans, str) else "")
        # Format 2: flat "answer"
        elif "answer" in parsed:
            ans = parsed.get("answer", "")
            answers.append(ans.strip() if isinstance(ans, str) else "")
        else:
            answers.append("")

    if not answers:
        return [""]

    return answers

def split_class_and_caption(text):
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
    parts = text.split(",")
    if len(parts) > 1:
        return parts[:-1], parts[-1].strip()
    # Fallback: no class found, treat entire string as caption
    return "", text.strip()


@EVALUATOR_REGISTRY.register()
class SQA3DEvaluator():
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
        self.reset()

    def reset(self):
        self.eval_dict = {
            'target_metric': [], 'em': [], 'em_refined': [],
            'cider': 0, 'bleu': 0, 'meteor': 0, 'rouge': 0,
        }
        self.total_count = 0
        self.save_results = []
        self.gt_sentence_mp = []
        self.pred_sentence_mp = []

    def answer_match(self, pred, gts):
        # return EM and refined EM
        for gt in gts:
            if pred == gt:
                return 1, 1
            elif ''.join(pred.split()) in ''.join(gt.split()):
                return 0, 1
            elif ''.join(gt.split()) in ''.join(pred.split()):
                return 0, 1
        return 0, 0

    def batch_metrics(self, data_dict):
        metrics = {}
        em = 0
        em_refined = 0
        if self.json_structure:
            raw_gt =  [[extract_answers(j)[0] for j in i] for i in data_dict['output_gt']]
            raw_pred = [extract_answers(i)[0] for i in data_dict['output_txt']]
        else:
            raw_gt = [[g[0].replace("<|object_ref_start|>", "").replace("<|object_ref_end|>", ",") ] for g in data_dict['output_gt']]
            raw_pred = [g.replace("<|object_ref_start|>", "").replace("<|object_ref_end|>", ",") for g in data_dict['output_txt']]
        gt_classes, output_gt = zip(*[split_class_and_caption(t[0]) for t in raw_gt])
        pred_classes, output_pred = zip(*[split_class_and_caption(t) for t in raw_pred])

        gt_classes = list(gt_classes)
        output_gt = [[g] for g in list(output_gt)]
        pred_classes = list(pred_classes)
        output_pred = list(output_pred)
        
        for answer_pred, answer_gts in zip(output_pred, output_gt):
            answer_pred = clean_answer(answer_pred)
            answer_gts = [clean_answer(gt) for gt in answer_gts]
            em_flag, em_refined_flag = self.answer_match(pred=answer_pred, gts=answer_gts)
            em += em_flag
            em_refined += em_refined_flag

            self.pred_sentence_mp.append([answer_pred])
            self.gt_sentence_mp.append(answer_gts)

        batch_size = len(output_gt)
        metrics['total_count'] = batch_size
        metrics['em'] = em / batch_size
        metrics['em_refined'] = em_refined / batch_size
        metrics['target_metric'] = metrics['em_refined']
        
        return metrics, output_gt, output_pred, raw_gt, raw_pred

    def update(self, data_dict):
        metrics, output_gt, output_pred, raw_gt, raw_pred = self.batch_metrics(data_dict)
        batch_size = metrics['total_count']
        self.total_count += batch_size
        if 'prompt_after_obj' in data_dict:
            prompt_after_obj='prompt_after_obj'
        elif 'prompt_after_obj_start' in data_dict:
            prompt_after_obj='prompt_after_obj_start'
        else:
            prompt_after_obj='prompt'
        for i in range(batch_size):
            self.save_results.append({
                # vision
                'source': data_dict['source'][i],
                'scene_id': data_dict['scene_id'][i],
                # language
                'instruction': data_dict[prompt_after_obj][i],
                'response_gt': output_gt[i],
                'response_pred': output_pred[i],
                'raw_gt': raw_gt[i],
                'raw_pred': raw_pred[i],
            })

        for key in self.eval_dict.keys():
            if key not in ['cider', 'bleu', 'meteor', 'rouge']:
                self.eval_dict[key].append(metrics[key] * batch_size)

    def record(self, split, is_main_process):
        # ngram metrics
        self.gt_sentence_mp = {k: v for k, v in enumerate(self.gt_sentence_mp)}
        self.pred_sentence_mp = {k: v for k, v in enumerate(self.pred_sentence_mp)}
        #print(self.gt_sentence_mp)
        #print(self.pred_sentence_mp)
        self.eval_dict['cider'] = self.cider_scorer.compute_score(self.gt_sentence_mp, self.pred_sentence_mp)[0]
        self.eval_dict['bleu'] = self.bleu_scorer.compute_score(self.gt_sentence_mp, self.pred_sentence_mp)[0][-1]
        self.eval_dict['meteor'] = self.meteor_scorer.compute_score(self.gt_sentence_mp, self.pred_sentence_mp)[0]
        self.eval_dict['rouge'] = self.rouge_scorer.compute_score(self.gt_sentence_mp, self.pred_sentence_mp)[0]

        # others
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
