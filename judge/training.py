"""Train the paper adapters on fixed supervision; evaluate only validation."""

from collections import Counter
import math
from pathlib import Path

import torch
import torch.distributed as dist

from pipeline import ROOT, corpus, digest, evaluate, metrics, profile, read, select_beta, write
from .questions import stage1_questions, stage2_questions
from .runner import load, score, setup


def learning_rate(step, config):
    if 'learning_rate' in config:
        return config['learning_rate']
    warmup = config['warmup_steps']
    peak, floor = config['learning_rate_peak'], config['learning_rate_final']
    if step <= warmup:
        return peak * step / warmup
    phase = (step - 1 - warmup) / max(1, config['total_updates'] - warmup - 1)
    return floor + (peak - floor) * (1 + math.cos(math.pi * phase)) / 2


def update(runtime, bundle, optimizer, examples, step, rank, world, stage, dataset, config):
    bundle.model.train()
    visual = bundle.model.get_base_model().model.visual
    visual.eval()
    if stage == 2 and dataset == 'dubai':
        for layer in visual.merger.modules():
            if hasattr(layer, 'lora_dropout'):
                layer.lora_dropout.train()
    optimizer.zero_grad(set_to_none=True)
    tasks = Counter(row['task'] for row in examples)
    loss_total = torch.zeros((), device='cuda')
    for offset in range(rank, len(examples), world):
        row = examples[offset]
        stride = 16 if dataset == 'dubai' and stage == 2 else 8
        batch = runtime.prepare_batch(bundle, [row], seed=17 + (step - 1) * stride + offset)
        with runtime.scoring_context(batch):
            if stage == 1:
                loss = runtime.loss_batch(bundle, batch)[0] * row.get('weight', 1.0) / len(examples)
            else:
                logits, mask = runtime.score_batch(bundle, batch)
                target = batch['targets'].float()
                logp = torch.where(mask, logits.float().log_softmax(-1), 0.)
                loss = -(target * logp).sum()
                if row['task'] == 'beam_caption_choice':
                    loss = loss + (target * target.clamp_min(1e-30).log()).sum()
                loss = loss / tasks[row['task']]
            loss.backward()
        loss_total += loss.detach()
    parameters = [parameter for group in optimizer.param_groups for parameter in group['params']]
    if world > 1:
        flat = torch.cat([(parameter.grad if parameter.grad is not None else torch.zeros_like(parameter)).flatten()
                          for parameter in parameters])
        dist.all_reduce(flat)
        for parameter, gradient in zip(parameters, flat.split([p.numel() for p in parameters]), strict=True):
            parameter.grad = gradient.view_as(parameter)
        dist.all_reduce(loss_total)
    torch.nn.utils.clip_grad_norm_(parameters, config['gradient_clip_norm'], error_if_nonfinite=True)
    rate = learning_rate(step, config)
    for group in optimizer.param_groups:
        group['lr'] = rate * group['scale']
    optimizer.step()
    return float(loss_total)


def training_sources(dataset, stage):
    directory = ROOT / 'data' / dataset
    rows = read(directory / f'stage{stage}_train.json')
    if any(row.get('dataset_split', row.get('split')) != 'train' for row in rows):
        raise ValueError('Judge supervision must come exclusively from Train.')
    if any(any(part.lower() in ('val', 'test') for part in Path(item['path']).parts)
           for row in rows for item in row['media']):
        raise ValueError('Judge training media includes Val/Test paths.')
    by_id = {row['id']: row for row in rows}
    plan = read(directory / f'stage{stage}_plan.json')
    if set(by_id) != {key for group in plan for key in group}:
        raise ValueError('Train supervision and recorded schedule disagree.')
    return by_id, plan


def validation_pool(dataset, val_beams):
    metadata = corpus(dataset, 'val')
    expected = [row['name'] for row in metadata]
    if val_beams is not None:
        blob = read(val_beams)
        if (blob['dataset'], blob['split']) != (dataset, 'val'):
            raise ValueError('Checkpoint selection requires a Val beam file for this dataset.')
        pools = blob['rows']
    else:
        pools = read(ROOT / 'data' / dataset / 'val_scores.json')
    if [row['name'] for row in pools] != expected:
        raise ValueError('Validation beam manifest does not match Val image order.')
    return metadata, {row['name']: {'name': row['name'], 'captions': row['captions']} for row in pools}


def train_judge(args):
    rank, world = setup()
    stage = 1 if args.component == 'stage1' else 2
    settings = profile(args.dataset)
    config = settings[args.component]
    by_id, plan = training_sources(args.dataset, stage)
    metadata, rows = validation_pool(args.dataset, args.val_beams)
    floor = None
    if stage == 1:
        adapter = None
        if not args.fresh_lora:
            adapter = args.initialization or ROOT / 'weights' / 'judge_initialization'
            if not (adapter / 'adapter_config.json').is_file():
                raise FileNotFoundError(f'Missing Stage 1 adapter in {adapter}. Use --initialization DIR or --fresh-lora.')
        questions = list(stage1_questions(args.dataset, metadata, rows))
        if args.dataset == 'levir':
            floor = metrics(args.dataset, metadata, [row['captions'][0] for row in rows.values()])['BLEU4']
    else:
        if args.previous is None:
            raise ValueError('Stage 2 requires --previous pointing to the Stage 1 training output.')
        receipt = read(args.previous / 'selection.json')
        if (receipt['dataset'], receipt['split'], receipt['stage']) != (args.dataset, 'val', 1):
            raise ValueError('The Stage 1 initialization must be selected on Val for this dataset.')
        adapter = args.previous / receipt['checkpoint']
        runtime, bundle = load(args.dataset, 1, args.base, args.images, adapter)
        scores = score(runtime, bundle, stage1_questions(args.dataset, metadata, rows), rank, world)
        for name, values in scores.items():
            rows[name]['stage1'] = values
        if args.dataset == 'levir':
            floor = evaluate(args.dataset, 'val', list(rows.values()), 0, stage1_only=True)[0]['BLEU4']
        stage1_digest = digest(adapter / 'adapter_model.safetensors')
        del bundle
        torch.cuda.empty_cache()
        questions = list(stage2_questions(args.dataset, metadata, rows, settings['templates']))
    extra = {'dropout': config.get('lora_dropout')} if stage == 2 else {}
    runtime, bundle = load(args.dataset, stage, args.base, args.images, adapter, trainable=True, **extra)
    language, merger = [], []
    for name, parameter in bundle.model.named_parameters():
        if parameter.requires_grad:
            (merger if '.visual.merger.' in name else language).append(parameter)
    groups = [{'params': language, 'scale': 1.0}]
    if merger:
        groups.append({'params': merger, 'scale': 1.0 if args.dataset == 'dubai' else .5})
    optimizer = torch.optim.AdamW(groups, lr=learning_rate(1, config),
                                  betas=tuple(config.get('optimizer_betas', (.9, .95))), weight_decay=0.)
    if args.output.exists():
        raise FileExistsError(args.output)
    if world > 1:
        dist.barrier()
    if rank == 0:
        args.output.mkdir(parents=True, exist_ok=False)
    if world > 1:
        dist.barrier()
    best = None
    if rank == 0 and stage == 2 and floor is not None:
        values, _ = evaluate(args.dataset, 'val', list(rows.values()), 0, stage1_only=True)
        write(args.output / 'selection.json', {'dataset': args.dataset, 'split': 'val', 'stage': 2,
              'step': 0, 'checkpoint': None, 'beta': 0.0, 'metrics': values,
              'val_bleu4_floor': floor, 'passed_floor': True, 'stage1_adapter_sha256': stage1_digest})
    endpoints = set(config['eval_steps']) | {len(plan)}
    for step, group in enumerate(plan, 1):
        loss = update(runtime, bundle, optimizer, [by_id[key] for key in group], step, rank, world, stage, args.dataset, config)
        if rank == 0 and (step == 1 or step % 20 == 0):
            print({'stage': stage, 'step': step, 'loss': loss}, flush=True)
        if step not in endpoints:
            continue
        scores = score(runtime, bundle, questions, rank, world)
        for name, values in scores.items():
            rows[name][f'stage{stage}'] = values
        if rank == 0:
            aggregate = list(rows.values())
            if stage == 1:
                values, _ = evaluate(args.dataset, 'val', aggregate, 0, stage1_only=True)
                candidate = {'metrics': values}
            else:
                candidate, curve = select_beta(args.dataset, aggregate)
                values, _ = evaluate(args.dataset, 'val', aggregate, 0)
                candidate = {**candidate, 'grid': curve, 'uncalibrated_metrics': values,
                             'stage1_adapter_sha256': stage1_digest}
            eligible = floor is None or values['BLEU4'] >= floor
            order = (values['CIDEr'], values['BLEU4'], -step)
            directory = f'step_{step:05d}'
            runtime.save_adapter(bundle, args.output / directory)
            result = {'dataset': args.dataset, 'split': 'val', 'stage': stage, 'step': step,
                      'checkpoint': directory, 'val_bleu4_floor': floor, 'passed_floor': eligible, **candidate}
            write(args.output / directory / 'val_metrics.json', result)
            print({key: val for key, val in result.items() if key != 'grid'}, flush=True)
            if eligible and (best is None or order > best):
                best = order
                write(args.output / 'selection.json', result)
        if world > 1:
            dist.barrier()
    if world > 1:
        dist.destroy_process_group()
    if stage == 1 and not (args.output / 'selection.json').is_file():
        raise RuntimeError('No Stage 1 checkpoint passed the validation BLEU-4 floor.')
