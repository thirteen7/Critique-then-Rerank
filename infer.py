"""Generate Beam-15 candidates, rerank them and evaluate the paper method."""

import argparse
import gc
import hashlib
import json
from pathlib import Path

from pipeline import DATASETS, ROOT, corpus, digest, evaluate, profile, read, select_beta, write


def frozen_report(dataset, rows, output, full, verify):
    config = profile(dataset)
    beta = config['beta']
    values, captions = evaluate(dataset, 'test', rows, beta, full=full)
    report = {'dataset': dataset, 'split': 'test', 'beta': beta, 'images': len(rows), 'metrics': values}
    if verify:
        val = read(ROOT / 'data' / dataset / 'val_scores.json')
        best, _ = select_beta(dataset, val)
        if best['beta'] != beta:
            raise ValueError(f'{dataset}: released beta does not match the validation optimum')
        expected = config['paper_metrics']
        for key in expected.keys() & values.keys():
            if round(values[key], 2) != expected[key]:
                raise ValueError(f'{dataset}: {key}={values[key]:.6f}; expected {expected[key]:.2f}')
        fingerprint = hashlib.sha256(json.dumps(captions, ensure_ascii=False, separators=(',', ':')).encode('utf-8')).hexdigest()
        if fingerprint != config['paper_prediction_sha256']:
            raise ValueError(f'{dataset}: per-image predictions do not match the paper artifact')
        report['paper_prediction_sha256'] = fingerprint
        report['val_selection'] = best
    write(output / 'metrics.json', report)
    write(output / 'predictions.json', [dict(name=row['name'], caption=text) for row, text in zip(rows, captions, strict=True)])
    print(json.dumps(report, ensure_ascii=False), flush=True)


def run_beam(args):
    from caption.runner import beam, features_for, initialize

    initialize()
    data = corpus(args.dataset, args.split)
    features = features_for(args.dataset, args.split, data, args)
    weights = args.generator or ROOT / 'weights' / args.dataset / 'generator.pt'
    captions = beam(args.dataset, features, weights, args.device)
    write(args.output, {'dataset': args.dataset, 'split': args.split,
                        'rows': [dict(name=row['name'], captions=text) for row, text in zip(data, captions, strict=True)]})


def rerank(args):
    from judge.questions import stage1_questions, stage2_questions
    from judge.runner import load, score, setup
    import torch
    import torch.distributed as dist

    source = read(args.beams)
    if (source['dataset'], source['split']) != (args.dataset, 'test'):
        raise ValueError('Final inference expects Test beams for the requested dataset')
    data = corpus(args.dataset, 'test')
    rows = {row['name']: row for row in source['rows']}
    if list(rows) != [row['name'] for row in data] or len(rows) != len(source['rows']):
        raise ValueError('Beam image names do not match the Test manifest')
    if any(len(row['captions']) != 15 for row in rows.values()):
        raise ValueError('Each image must have exactly 15 candidate captions')
    rank, world = setup()
    weights = ROOT / 'weights' / args.dataset
    receipt = read(args.trained / 'selection.json') if args.trained else None
    if receipt:
        if (receipt['dataset'], receipt['split'], receipt['stage']) != (args.dataset, 'val', 2):
            raise ValueError('The Stage 2 checkpoint receipt must be selected on Val for this dataset')
        previous = read(args.stage1 / 'selection.json')
        if (previous['dataset'], previous['split'], previous['stage']) != (args.dataset, 'val', 1):
            raise ValueError('The Stage 1 checkpoint receipt must be selected on Val for this dataset')
        if receipt['stage1_adapter_sha256'] != digest(args.stage1 / previous['checkpoint'] / 'adapter_model.safetensors'):
            raise ValueError('Stage 1 is not the checkpoint used to train and validate Stage 2')
        adapters = [args.stage1 / previous['checkpoint']]
        if receipt['checkpoint'] is not None:
            adapters.append(args.trained / receipt['checkpoint'])
    else:
        adapters = [weights / 'stage1', weights / 'stage2']
    templates = profile(args.dataset)['templates']
    for stage, adapter in enumerate(adapters, 1):
        questions = stage1_questions(args.dataset, data, rows) if stage == 1 else stage2_questions(args.dataset, data, rows, templates)
        runtime, bundle = load(args.dataset, stage, args.base, args.images, adapter)
        for name, values in score(runtime, bundle, questions, rank, world).items():
            rows[name][f'stage{stage}'] = values
        del bundle
        gc.collect()
        torch.cuda.empty_cache()
    if rank == 0:
        packed = list(rows.values())
        write(args.output / 'scores.json', packed)
        if receipt:
            values, captions = evaluate(args.dataset, 'test', packed, receipt['beta'], full=args.full)
            report = {'dataset': args.dataset, 'split': 'test', 'beta': receipt['beta'],
                      'images': len(packed), 'metrics': values}
            write(args.output / 'metrics.json', report)
            write(args.output / 'predictions.json', [dict(name=row['name'], caption=text)
                  for row, text in zip(packed, captions, strict=True)])
            print(json.dumps(report, ensure_ascii=False), flush=True)
        else:
            frozen_report(args.dataset, packed, args.output, args.full, verify=False)
    if world > 1:
        dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    replay = commands.add_parser('replay', help='Verify the released checkpoints using archived candidate and slot scores')
    replay.add_argument('dataset', choices=(*DATASETS, 'all'))
    replay.add_argument('--output', type=Path, default=ROOT / 'outputs' / 'paper')
    replay.add_argument('--full', action='store_true', help='Also compute METEOR, ROUGE-L and the composite metric')
    beam = commands.add_parser('beam', help='Generate native Beam-15 candidates from the published decoder')
    beam.add_argument('dataset', choices=DATASETS)
    beam.add_argument('--split', choices=('val', 'test'), default='test')
    beam.add_argument('--output', type=Path, required=True)
    beam.add_argument('--generator', type=Path)
    beam.add_argument('--images', type=Path)
    beam.add_argument('--visual', type=Path)
    beam.add_argument('--features', type=Path)
    beam.add_argument('--device', default='cuda')
    run = commands.add_parser('rerank', help='Score new Beam-15 candidates with both Elephant adapters')
    run.add_argument('dataset', choices=DATASETS)
    run.add_argument('--images', type=Path, required=True)
    run.add_argument('--base', type=Path, required=True)
    run.add_argument('--beams', type=Path, required=True)
    run.add_argument('--output', type=Path, required=True)
    run.add_argument('--stage1', type=Path, help='Val-selected Stage 1 training output; use with --trained')
    run.add_argument('--trained', type=Path, help='Val-selected Stage 2 training output; use with --stage1')
    run.add_argument('--full', action='store_true')
    args = parser.parse_args()
    if args.command == 'beam':
        if not (args.features or args.images and args.visual):
            beam.error('pass --features or both --images and --visual')
        run_beam(args)
    elif args.command == 'rerank':
        if bool(args.stage1) != bool(args.trained):
            run.error('pass both --stage1 and --trained, or neither')
        rerank(args)
    else:
        for dataset in DATASETS if args.dataset == 'all' else (args.dataset,):
            rows = read(ROOT / 'data' / dataset / 'test_scores.json')
            frozen_report(dataset, rows, args.output / dataset, args.full, verify=True)


if __name__ == '__main__':
    main()
