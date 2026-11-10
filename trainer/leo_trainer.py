import math
import os
from datetime import timedelta
from math import ceil

import torch
import torch.nn as nn
from accelerate import DistributedDataParallelKwargs
from accelerate.logging import get_logger
from accelerate.utils import InitProcessGroupKwargs, ProjectConfiguration, set_seed
from omegaconf import OmegaConf
from tqdm import trange

from common.io_utils import make_dir
from common.misc import CustomAccelerator
from data.build import build_dataloader_leo
from evaluator.build import build_eval_leo
#from model.leo_agent import LeoAgent

#from model.gsplan_agent import GSAgent

#from model.gsvlm_agent import GSAgent
#from model.gs_agent import GSAgent
from trainer.build import build_optim, build_param_groups, latest_checkpoint, TRAINER_REGISTRY, Tracker

logger = get_logger(__name__)

model_parallel_classes = (
    nn.parallel.DistributedDataParallel,
    nn.DataParallel,
)


@TRAINER_REGISTRY.register()
class LeoTrainer():
    def __init__(self, cfg):
        set_seed(cfg.rng_seed)
        self.exp_dir = cfg.exp_dir
        self.mode = cfg.mode
        self.gaussianvlm = getattr(cfg.vision3d, 'gaussianvlm_model', False)
        if self.gaussianvlm:
            from model.gs_agent import GSAgent
        else:
            from model.gsvlm_agent import GSAgent
        self.infonce_coeff = getattr(cfg.vision3d, 'infonce_coeff', [0.0])
        self.infonce_const = getattr(cfg.vision3d, 'infonce_const', [0.0])
        if len(self.infonce_coeff) == 1:
            self.infonce_coeff = float(self.infonce_coeff[0])
            self.attn_coeff = 0
            self.ce_coeff = 1.0
            self.speed_attn = 0
            self.speed_ce = 0
        else:
            self.ce_coeff = float(self.infonce_coeff[1])
            self.attn_coeff = float(self.infonce_coeff[2])
            self.infonce_coeff = float(self.infonce_coeff[0])            
            self.speed_ce = int(self.infonce_const[1])
            self.speed_attn = int(self.infonce_const[2])
            self.speed_infonce = int(self.infonce_const[0])

        

        # initialize accelerator
        ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
        init_kwargs = InitProcessGroupKwargs(timeout=timedelta(seconds=800))
        kwargs = ([ddp_kwargs] if cfg.num_gpu > 1 else []) + [init_kwargs]
        gradient_accumulation_steps = cfg.training.get('gradient_accumulation_steps', 1)

        self.accelerator = CustomAccelerator(
            project_config=ProjectConfiguration(
                project_dir=self.exp_dir,
                automatic_checkpoint_naming=True,
                # how many rolling save_state() checkpoints to keep in exp_dir/checkpoints.
                # These are FULL states (model + optimizer + scheduler), a few hundred MB
                # each, so 15-epoch runs used to sit on several GB of them. Only the newest
                # is ever read (resume uses latest_checkpoint), so 2 = one to resume from
                # plus one as a fallback if the newest is truncated by a mid-write kill.
                # best.pth / best_last.pth are saved separately and are NOT affected.
                total_limit=OmegaConf.select(cfg, "training.checkpoint_total_limit", default=2),
            ),
            #find_unused_parameters=True,
            gradient_accumulation_steps=gradient_accumulation_steps,
            log_with=cfg.logger.name,
            kwargs_handlers=kwargs
        )

        # dataset, dataloader, evaluator
        self.eai_task_sources = ['hm3d', 'mp3d', 'cliport']
        self.data_loaders = {'train': {}, 'val': {}, 'test': {}}
        self.evaluators = {}
        self.eval_metrics = {}
        for task_name in cfg.task.keys():
            if cfg.task[task_name] and 'dataset' in cfg.task[task_name]:
                for mode in cfg.task[task_name].mode:
                    self.data_loaders[mode][task_name] = build_dataloader_leo(
                        cfg=cfg, split=mode, dataset_name=cfg.task[task_name].dataset,
                        dataset_wrapper_name=cfg.task[task_name].dataset_wrapper, dataset_wrapper_args=cfg.task[task_name].dataset_wrapper_args,
                        dataloader_args=cfg.task[task_name].train_dataloader_args if mode == 'train' else cfg.task[task_name].eval_dataloader_args,
                    )
                if 'evaluator' in cfg.task[task_name]:
                    self.evaluators[task_name] = build_eval_leo(cfg, task_name, cfg.task[task_name].evaluator)
                    self.eval_metrics[task_name] = 0

        assert len(self.data_loaders['train']) <= 1, "LEO requires only one training set"

        # prepare dataloaders
        all_loaders, all_loader_keys = [], []
        for mode, loaders in self.data_loaders.items():
            for task, loader in loaders.items():
                all_loader_keys.append((mode, task))
                all_loaders.append(loader)
                # Note to self: up to here - correct
        accelerate_loaders = self.accelerator.prepare(*all_loaders)
        if len(accelerate_loaders) >20:
            for k in all_loader_keys:
                self.data_loaders[k[0]][k[1]] =accelerate_loaders

        else:
            for k, v in zip(all_loader_keys, accelerate_loaders):
                self.data_loaders[k[0]][k[1]] = v

        # build model
        self.model = GSAgent(cfg)
        learnable_named_params = self.model.get_learnable_named_params()
        self.accelerator.learn_params_list = list(learnable_named_params.keys())
        # flat list unless training.optim.param_groups is set (see trainer/build.py)
        optim_params = build_param_groups(cfg, learnable_named_params)

        # prepare model, optimizer and scheduler
        total_steps = ceil(len(list(self.data_loaders['train'].values())[0]) / gradient_accumulation_steps) * cfg.task.training.epochs
        self.optimizer, self.scheduler = build_optim(cfg, optim_params, total_steps=total_steps)
        self.model, self.optimizer, self.scheduler = self.accelerator.prepare(self.model, self.optimizer, self.scheduler)

        # training.ddp_touch_unused (default OFF): add a mathematically-zero term
        # 0 * sum(p.sum()) over all trainable params to the loss, so EVERY trainable
        # param appears in the autograd graph and receives a DEFINED (zero) gradient
        # instead of None. Fixes the DDP "Encountered gradient which is undefined,
        # but still allreduced by DDP reducer" crash, which fires when a conditional
        # branch in the multi-task graph leaves a graph-reachable trainable param
        # ungradiented on some batch. Contributes exactly 0 to every gradient, so
        # the optimisation trajectory is unchanged; it only makes grads defined.
        # OFF by default so single-GPU runs (no DDP reducer) skip the small extra
        # reduction, and so an in-flight job re-importing this file is unaffected.
        self.ddp_touch_unused = bool(cfg.training.get('ddp_touch_unused', False))
        self._touch_params = (
            [p for p in self.model.parameters() if p.requires_grad]
            if self.ddp_touch_unused else []
        )
        if self.ddp_touch_unused:
            logger.info(f"[ddp_touch_unused] on: touching {len(self._touch_params)} "
                        f"trainable tensors each step to keep DDP grads defined")

        self.exp_tracker = Tracker(cfg)
        self.accelerator.register_for_checkpointing(self.exp_tracker)

        # load checkpoints
        resume_ckpt = latest_checkpoint(os.path.join(self.exp_dir, 'checkpoints'))
        self_best_ckpt = os.path.join(self.exp_dir, 'best.pth')
        if self.mode == 'train':
            if resume_ckpt and not cfg.pretrained_ckpt_path:
                load_model_only = False
                self.pretrained_ckpt_path = resume_ckpt
                logger.info(f"Train: resume and load state from {self.pretrained_ckpt_path}")
            elif cfg.pretrained_ckpt_path and os.path.exists(cfg.pretrained_ckpt_path):
                load_model_only = True
                self.pretrained_ckpt_path = cfg.pretrained_ckpt_path
                logger.info(f"Train: start and load model from {self.pretrained_ckpt_path}")
            else:
                self.pretrained_ckpt_path = None
                logger.info("Train: start from scratch")
                
        else:
            if os.path.exists(self_best_ckpt) and not cfg.pretrained_ckpt_path:
                self.pretrained_ckpt_path = self_best_ckpt
                load_model_only = True
            elif cfg.pretrained_ckpt_path and os.path.exists(cfg.pretrained_ckpt_path):
                self.pretrained_ckpt_path = cfg.pretrained_ckpt_path
                load_model_only = True
            elif resume_ckpt and not cfg.pretrained_ckpt_path:
                load_model_only = False
                self.pretrained_ckpt_path = resume_ckpt
                logger.info(f"Val: resume and load state from {self.pretrained_ckpt_path}")
            else:
                raise ValueError("No checkpoint to load for evaluation")
            logger.info(f"Eval: load model from {self.pretrained_ckpt_path}")

        if self.pretrained_ckpt_path is not None:
            self.load(path=self.pretrained_ckpt_path, model_only=load_model_only)

        # misc
        self.epochs = cfg.training.epochs
        self.grad_norm = cfg.training.grad_norm
        self.val_interval = cfg.eval.val_interval
        self.num_batch_val = cfg.eval.num_batch_val
        # W&B auth comes from the environment (WANDB_API_KEY) or `wandb login`;
        # never hardcode the key here.
        if not os.environ.get('WANDB_API_KEY'):
            logger.warning("WANDB_API_KEY is not set; wandb will fall back to `wandb login` credentials")
        self.accelerator.init_trackers(
            project_name=cfg.name,
            config=OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True),
            init_kwargs={
                'wandb': {
                    'name': self.exp_tracker.exp_name, 'entity': cfg.logger.entity,
                    'id': self.exp_tracker.run_id, 'resume': True
                }
            }
        )

    def forward(self, data_dict, inference=False):
        if inference:
            if isinstance(self.model, model_parallel_classes):
                return self.model.module.generate(data_dict)
            else:
                return self.model.generate(data_dict)
        else:
            return self.model(data_dict)

    def backward(self, loss):
        self.optimizer.zero_grad()
        self.accelerator.backward(loss)
        if self.grad_norm is not None and self.accelerator.sync_gradients:
            self.accelerator.clip_grad_norm_(self.model.parameters(), self.grad_norm)
        self.optimizer.step()
        self.scheduler.step()
        
    def get_lambda(self, epoch, len_loader, loader_step, coeff=1.0, speed=0):
        if speed==0:
            return coeff
        
        step = epoch * len_loader + loader_step
        total_steps = self.epochs * len_loader 

        if speed == 1: # increasing infonce coeff
            return coeff * min(1.0, step / total_steps)
        elif speed == -2: # decreasing infonce coeff
            return max(0.2, coeff * math.exp(-step / 2000))
        elif speed==2:
            return max(0.3, coeff * (1- math.exp(-step / 10000)))
        else:
            return coeff * max(0.0, 1 - step / total_steps)

    def train_step(self, epoch):
        logger.info(f"Start training epoch {epoch+1}")
        self.model.train()
        loader = list(self.data_loaders['train'].values())[0]
        pbar = trange(len(loader), disable=(not self.accelerator.is_main_process))

        if self.exp_tracker.loader_step > 0:
            logger.info(f"Skip the first {self.exp_tracker.loader_step} batches")
            loader = self.accelerator.skip_first_batches(loader, self.exp_tracker.loader_step)
            pbar.update(self.exp_tracker.loader_step)

        len_loader = len(loader)
        loader_step = 0
        for data_dict in loader:
            with self.accelerator.accumulate(self.model):
                # forward
                data_dict = self.forward(data_dict, inference=False)
                if self.infonce_coeff > 0:
                    loss_ce = data_dict['loss']
                    loss_nce = data_dict.get('loss_nce', 0.0)
                    loss_attn = data_dict.get('loss_attn', 0.0)

                    lambda_nce = self.get_lambda(epoch, len_loader, loader_step, self.infonce_coeff, speed=self.infonce_const)
                    lambda_ce = self.get_lambda(epoch, len_loader, loader_step, self.ce_coeff, self.speed_ce)
                    lambda_attn = self.get_lambda(epoch, len_loader, loader_step, self.attn_coeff, self.speed_attn)
                    loss =  lambda_ce*loss_ce + lambda_nce *  loss_nce + lambda_attn * loss_attn
                    data_dict['loss_ce'] = data_dict['loss']
                    data_dict['loss'] = loss
                    loss_all = loss.mean()
                    loss_dict = {'overall': loss_all, 'ce': loss_ce.mean(), 'nce': loss_nce.mean() if loss_nce != 0.0 else 0.0, 'attn': loss_attn.mean() if loss_attn != 0.0 else 0.0, 
                                 'lambda_nce': lambda_nce, 'lambda_ce': lambda_ce, 'lambda_attn': lambda_attn}
                    
                else:
                    # calculate loss and optimize
                    loss = data_dict['loss']
                
                    loss_all = loss.mean()
                    # record
                    loss_dict = {'overall': loss_all}
                
                loss_dict.update({'txt': loss_all})

                # See __init__: force every trainable param into the graph with a
                # zero-valued contribution so DDP never sees an undefined gradient.
                # Added AFTER loss_dict is built, so logged losses are unchanged;
                # reassigning the local `loss_all` does not touch the tensor object
                # already stored in loss_dict.
                if self.ddp_touch_unused:
                    touch = sum(p.sum() for p in self._touch_params)
                    loss_all = loss_all + 0.0 * touch

                self.backward(loss_all)
                self.log(loss_dict, mode='train', task='loss')
                self.exp_tracker.step_loader()
                pbar.update(1)
                loader_step += 1
        logger.info(f"Finish training epoch {epoch+1}")

    @torch.no_grad()
    def val_step(self, epoch):
        logger.info(f"Start validation epoch {epoch+1}")
        self.model.eval()
        for task_name in self.evaluators.keys():
            if task_name in self.data_loaders['val']:
                loader = self.data_loaders['val'][task_name]
                pbar = trange(len(loader), disable=(not self.accelerator.is_main_process))
                for i, data_dict in enumerate(loader):
                    if i >= self.num_batch_val:
                        break
                    # inference
                    data_dict = self.forward(data_dict, inference=True)

                    # gather
                    data_dict_non_tensor = {k: v for k, v in data_dict.items() if not isinstance(v, torch.Tensor)}
                    #for k, v in data_dict.items():
                    #    breakpoint()
                    data_dict_non_tensor = self.accelerator.gather_for_metrics(data_dict_non_tensor)
                    data_dict = {k: v for k, v in data_dict.items() if isinstance(v, torch.Tensor)}
                    data_dict = self.accelerator.gather_for_metrics(data_dict)
                    data_dict.update(data_dict_non_tensor)

                    self.evaluators[task_name].update(data_dict)
                    pbar.update(1)

                _, results = self.evaluators[task_name].record(
                    split='val', is_main_process=self.accelerator.is_main_process
                )

                self.eval_metrics[task_name] = results['target_metric']
                self.log(results, mode='val', task=task_name)
                logger.info(f"{task_name}: {results}")
                self.evaluators[task_name].reset()

        # simply summing up
        overall_avg_metrics = sum(list(self.eval_metrics.values())) / len(self.eval_metrics)
        self.log({'avg_metrics': overall_avg_metrics}, mode='val', task='overall')
        if overall_avg_metrics > self.exp_tracker.overall_best_result:
            is_best = True
            self.exp_tracker.overall_best_result = overall_avg_metrics
        else:
            is_best = False
        logger.info(f"Finish validation epoch {epoch+1}, is_best = {is_best}")
        return is_best

    @torch.no_grad()
    def test_step(self):
        logger.info("Start final testing")
        self.model.eval()
        for task_name in self.evaluators.keys():
            if task_name in self.data_loaders['test']:
                loader = self.data_loaders['test'][task_name]
                pbar = trange(len(loader), disable=(not self.accelerator.is_main_process))
                for data_dict in loader:
                    data_dict = self.forward(data_dict, inference=True)

                    data_dict_non_tensor = {k: v for k, v in data_dict.items() if not isinstance(v, torch.Tensor)}
                    data_dict_non_tensor = self.accelerator.gather_for_metrics(data_dict_non_tensor)
                    data_dict = {k: v for k, v in data_dict.items() if isinstance(v, torch.Tensor)}
                    data_dict = self.accelerator.gather_for_metrics(data_dict)
                    data_dict.update(data_dict_non_tensor)

                    self.evaluators[task_name].update(data_dict)
                    pbar.update(1)

                _, results = self.evaluators[task_name].record(
                    split='test', is_main_process=self.accelerator.is_main_process
                )

                self.log(results, mode='test', task=task_name)
                logger.info(f"{task_name}: {results}")
                self.evaluators[task_name].reset()

        logger.info("Finish testing")

    def log(self, results, mode='train', task='default'):
        log_dict = {}
        for key, val in results.items():
            log_dict[f'{mode}/{task}/{key}'] = val

        if mode == 'train':
            lrs = self.scheduler.get_lr()
            for i, lr in enumerate(lrs):
                log_dict[f'train/lr/group_{i}'] = lr

        self.accelerator.log(log_dict)

    def save(self, name='best.pth', model_only=False):
        if model_only:
            path = os.path.join(self.exp_dir, name)
            make_dir(path)
            model_state_dict = self.accelerator.get_state_dict(self.model)
            # automatically filter non-learnable params, and save on main_process
            self.accelerator.save(model_state_dict, os.path.join(path, 'pytorch_model.bin'))
        else:
            self.accelerator.save_state()   # automatic_checkpoint_naming = True -> self.exp_dir / checkpoints

    def load(self, path, model_only=False):
        if model_only:
            if not os.path.exists(os.path.join(path, 'pytorch_model.bin')):
                self.accelerator.load_state(path, strict=False)
            else:
                model_state_dict = torch.load(os.path.join(path, 'pytorch_model.bin'))
                if isinstance(self.model, model_parallel_classes):
                    self.model.module.load_state_dict(model_state_dict, strict=False)
                else:
                    self.model.load_state_dict(model_state_dict, strict=False)
        else:
            # resume training
            self.accelerator.load_state(path, strict=False)
            self.accelerator.project_configuration.iteration = int(str(path)[-1]) + 1
        logger.info(f"Successfully loaded from {str(path)}, load_model_only = {model_only}")

    def run(self):
        if self.mode == 'val':
            self.val_step(self.exp_tracker.epoch)
            self.accelerator.wait_for_everyone()
            self.accelerator.end_training()
        else:
            if self.mode == 'train':
                
                start_epoch = self.exp_tracker.epoch
                if start_epoch > 0:
                    self.save('best_interm.pth', model_only=True)
                    if (start_epoch + 1) % self.val_interval == 0 :#or (epoch + 1) < 3:
                        is_best = self.val_step(start_epoch)
                        if is_best:
                            self.save('best.pth', model_only=True)   # save the best checkpoint
                            self.accelerator.wait_for_everyone()
                    start_epoch += 1
                    self.exp_tracker.step()
                
                for epoch in range(start_epoch, self.epochs):
                    self.train_step(epoch)
                    
                    self.save(model_only=False)   # automatic checkpointing
                    if (epoch + 1) % self.val_interval == 0 :#or (epoch + 1) < 3:
                        is_best = self.val_step(epoch)
                        if is_best:
                            self.save('best.pth', model_only=True)   # save the best checkpoint
                            self.accelerator.wait_for_everyone()
                    self.exp_tracker.step()
                    self.accelerator.wait_for_everyone()

                # load best checkpoint for test
                logger.info("Training finished, load best checkpoint for testing")
                best_pth_path = os.path.join(self.exp_dir, 'best.pth')
                if not os.path.exists(best_pth_path):
                    is_best = self.val_step(self.epochs)
                    if is_best:
                        self.save('best.pth', model_only=True)   # save the best checkpoint
                        self.accelerator.wait_for_everyone()
                        

                    self.exp_tracker.step()
                    self.save(model_only=False)   # automatic checkpointing
                    self.accelerator.wait_for_everyone()

                if not os.path.exists(best_pth_path):
                    # no validation ever beat the initial best (0), e.g. a diverged or very
                    # short run: keep the final model as best.pth instead of crashing below
                    logger.warning("No validation improved over 0; saving the final model as best.pth")
                    self.save('best.pth', model_only=True)
                    self.accelerator.wait_for_everyone()

                self.save('best_last.pth', model_only=True)   # save the best checkpoint
                self.accelerator.wait_for_everyone()
                self.load(best_pth_path, model_only=True)

            self.test_step()
            self.accelerator.wait_for_everyone()
            self.accelerator.end_training()
            '''
            best_pth_path = os.path.join(self.exp_dir, 'best.pth')
            if not os.path.exists(best_pth_path):
                self.load(best_pth_path, model_only=True)

            self.test_step()
            self.accelerator.wait_for_everyone()
            self.accelerator.end_training()
            '''