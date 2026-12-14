"""Train the Critique-then-Rerank generator or one of its decision stages."""

import argparse
from pathlib import Path

from pipeline import DATASETS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('component', choices=('generator', 'stage1', 'stage2'))
    parser.add_argument('dataset', choices=DATASETS)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--images', type=Path)
    parser.add_argument('--visual', type=Path, help='Source CE checkpoint with frozen visual modules')
    parser.add_argument('--ce', type=Path, help='Separate CE decoder initialization, if not included in --visual')
    parser.add_argument('--features', type=Path, help='Optional folder containing train.pt and val.pt')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--base', type=Path, help='Local pinned Elephant base snapshot')
    initialization = parser.add_mutually_exclusive_group()
    initialization.add_argument('--initialization', type=Path, help='Stage 1 warm-start LoRA directory')
    initialization.add_argument('--fresh-lora', action='store_true', help='Start Stage 1 with new LoRA parameters')
    parser.add_argument('--previous', type=Path, help='Val-selected Stage 1 training output for Stage 2')
    parser.add_argument('--val-beams', type=Path, help='Val beam JSON produced by infer.py beam')
    args = parser.parse_args()
    if args.component != 'stage1' and (args.initialization or args.fresh_lora):
        parser.error('--initialization and --fresh-lora apply only to stage1')
    if args.component == 'generator':
        if not (args.ce or args.visual) or not (args.features or args.images and args.visual):
            parser.error('generator requires a CE initialization and either images with visual weights or frozen features')
        from caption.runner import train_generator

        train_generator(args)
    else:
        if not (args.base and args.images):
            parser.error('judge training requires --base and --images')
        if args.component == 'stage2' and args.previous is None:
            parser.error('stage2 requires --previous pointing to a Val-selected Stage 1 run')
        from judge.training import train_judge

        train_judge(args)


if __name__ == '__main__':
    main()
