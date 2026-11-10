import json
import re
import numpy as np
from pathlib import Path
from evaluator.build import EVALUATOR_REGISTRY
from evaluator.ngram_metrics.bleu.bleu import Bleu
from evaluator.ngram_metrics.cider.cider import Cider
from evaluator.ngram_metrics.meteor.meteor import Meteor
from evaluator.ngram_metrics.rouge.rouge import Rouge





@EVALUATOR_REGISTRY.register()
class ClassificationEvaluator:
    def __init__(self, cfg, task_name):
        self.task_name = task_name

        # Caption scorers (evaluate the class label as a caption)
        #self.cider_scorer  = Cider()
        #self.bleu_scorer   = Bleu()
        #self.meteor_scorer = Meteor()
        #self.rouge_scorer  = Rouge()

        self.best_result = -np.inf
        self.save_dir = Path(cfg.exp_dir) / 'eval_results' / task_name
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.reset()

    def reset(self):
        self.total_count   = 0
        self.cls_correct   = 0

        # For ngram metrics on class labels
        self.pred_sentence_mp = []
        self.gt_sentence_mp   = []

        self.save_results  = []
        self.eval_dict     = {
            'target_metric': [],
            'cls_correct': [],
        }

    def batch_metrics(self, data_dict):
        """
        Expects data_dict to contain:
          - 'output_txt':  List[str]   model predictions (raw text)
          - 'output_gt':   List[str]   ground truth strings in same format
                           OR
                           List[List[str]] for multiple GT annotations per sample
        """
        preds = data_dict['output_txt']

        # Normalise GT to always be List[List[str]]
        raw_gts = [ g.replace("<|object_ref_start|>", "").replace("<|object_ref_end|>","") for g in data_dict['output_gt']]
        if isinstance(raw_gts[0], str):
            gts = [[g.replace("<|object_ref_start|>", "").replace("<|object_ref_end|>","")] for g in raw_gts]
        else:
            gts = [[g[0].replace("<|object_ref_start|>", "").replace("<|object_ref_end|>","")] for g in raw_gts]

        metrics = {
            'total_count':    len(preds),
            'cls_correct':    0,
        }

        for pred_text, gt_texts in zip(preds, gts):
            pred_cls=  pred_text

            # Parse all GT annotations; take best IoU across them
            cls_matched = False

            gt_cls = gt_texts[0]  # only one GT per sample in this dataset

            
            if pred_cls == gt_cls.lower():
                cls_matched = True

            metrics['cls_correct'] += int(cls_matched)


            # Accumulate for ngram scoring on class labels
            self.pred_sentence_mp.append([pred_cls])
            self.gt_sentence_mp.append([
                gt_cls
            ])
        return metrics

    def update(self, data_dict):
        metrics   = self.batch_metrics(data_dict)
        bsz       = metrics['total_count']
        self.total_count += bsz
        self.cls_correct += metrics['cls_correct']


        prompt_key = 'prompt_after_obj' if 'prompt_after_obj' in data_dict else 'prompt'
        for i in range(bsz):
            self.save_results.append({
                'source':       data_dict['source'][i],
                'scene_id':     data_dict['scene_id'][i],
                'instruction':  data_dict[prompt_key][i],
                'response_gt':  data_dict['output_gt'][i],
                'response_pred': data_dict['output_txt'][i],
            })

        # Accumulate per-batch scalars for later averaging
        n = bsz
        for key in self.eval_dict:
            #if key in ['cider', 'bleu', 'meteor', 'rouge']:
            #    continue
            if key == 'cls_correct':
                self.eval_dict[key].append(metrics['cls_correct'])
            elif key == 'target_metric':
                pass  # computed in record()

    def record(self, split, is_main_process):
        n = self.total_count

        # Ngram metrics on predicted class labels
        gt_mp   = {k: v for k, v in enumerate(self.gt_sentence_mp)}
        pred_mp = {k: v for k, v in enumerate(self.pred_sentence_mp)}
        #self.eval_dict['cider']  = self.cider_scorer.compute_score(gt_mp, pred_mp)[0]
        #self.eval_dict['bleu']   = self.bleu_scorer.compute_score(gt_mp, pred_mp)[0][-1]
        #self.eval_dict['meteor'] = self.meteor_scorer.compute_score(gt_mp, pred_mp)[0]
        #self.eval_dict['rouge']  = self.rouge_scorer.compute_score(gt_mp, pred_mp)[0]

        # Reduce accumulated sums → rates
        for key in self.eval_dict:
            #if key in ['cider', 'bleu', 'meteor', 'rouge', 'target_metric']:
            #    continue
            self.eval_dict[key] = sum(self.eval_dict[key]) / n

        # Target metric: joint cls+loc accuracy at IoU@0.25
        self.eval_dict['target_metric'] = self.eval_dict['cls_correct']
 
        is_best = self.eval_dict['target_metric'] > self.best_result
        if is_best:
            self.best_result = self.eval_dict['target_metric']
        if (is_best or split == 'test') and is_main_process:
            with open(str(self.save_dir / 'results1.json'), 'w') as f:
                json.dump(self.save_results, f, indent=2)

        return is_best, self.eval_dict