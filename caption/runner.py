"""Frozen feature extraction, decoding and SCST for the candidate generator."""

import math
import os
import random

import numpy as np
from PIL import Image
import torch

from pipeline import ROOT, corpus, metrics, profile, read, write
from .beam import beam_sequences
from .model import load_captioner
from .visual import FrozenVisualModel


def initialize():
    random.seed(17)
    np.random.seed(17)
    torch.manual_seed(17)
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False


def get_vocab(dataset):
    return read(ROOT / 'data' / dataset / 'vocab.json')


def native_captioner(dataset, weights, device):
    vocab = get_vocab(dataset)
    native_to_word = {1 if value == 1 else value - 2: word for word, value in vocab.items() if value == 1 or value >= 4}
    return load_captioner(vocab, weights, device), native_to_word


def image_features(dataset, split, records, image_root, weights, device):
    extractor = FrozenVisualModel(weights, device)
    batch_size = 1 if dataset == 'levir' and split != 'train' else 16
    chunks = []
    for offset in range(0, len(records), batch_size):
        pairs = []
        for record in records[offset:offset + batch_size]:
            tensors = []
            for name in record['media']:
                with Image.open(image_root / name) as image:
                    image = image.convert('RGB')
                    if dataset == 'dubai':
                        image = image.resize((256, 256), Image.Resampling.BILINEAR)
                    tensors.append(extractor.preprocess(image))
            pairs.append(tensors)
        before, after = (torch.stack(period).to(device) for period in zip(*pairs, strict=True))
        features = extractor(before, after)
        if not features.isfinite().all():
            raise RuntimeError(f'{dataset}/{split}: non-finite visual features at offset {offset}')
        chunks.append(features.cpu())
    return torch.cat(chunks)


def features_for(dataset, split, records, args):
    names = [row['name'] for row in records]
    if args.features is not None:
        value = torch.load(args.features / f'{split}.pt', map_location='cpu', mmap=True, weights_only=True)
        if value['names'][:len(names)] != names or value['features'].shape[1:] != (768, 49):
            raise ValueError(f'{dataset}/{split}: feature cache names or dimensions do not match')
        return value['features'][:len(names)]
    if args.images is None or args.visual is None:
        raise ValueError('Pass --features, or both --images and --visual.')
    return image_features(dataset, split, records, args.images, args.visual, args.device)


def decode(words, sequence):
    output = []
    for token in sequence:
        if token == 0:
            break
        output.append(words[token])
    return ' '.join(output)


@torch.no_grad()
def beam(dataset, features, weights, device):
    model, words = native_captioner(dataset, weights, device)
    model.eval()
    captions = []
    for group in features.split(16):
        beams, _ = beam_sequences(model, group.to(device), width=15)
        captions.extend([[decode(words, path) for path in image] for image in beams])
    return captions


class Reward:
    def __init__(self, references, vocab):
        from vendor.cider_reward.ciderD_scorer import CiderScorer

        def native(word):
            number = vocab.get(word, 1)
            return str(number - 2 if number >= 4 else 1)

        self.references = [[' '.join([*(native(word) for word in tokens), '0']) for tokens in row['references']]
                           for row in references]
        self.scorer = CiderScorer(df_mode='corpus')
        for group in self.references:
            self.scorer.cook_append(None, group)
        self.scorer.compute_doc_freq()
        self.scorer.ref_len = np.log(len(self.references))

    def advantages(self, sampled, baseline, indices, samples):
        def encode(sequence):
            end = sequence.index(0) + 1 if 0 in sequence else len(sequence)
            return ' '.join(map(str, sequence[:end]))

        reward = []
        sampled = sampled.tolist()
        for position, (reference_id, greedy) in enumerate(zip(indices, baseline.tolist(), strict=True)):
            candidates = sampled[position * samples:(position + 1) * samples] + [greedy]
            scores = self.scorer.my_get_cider(self.references[reference_id], [encode(seq) for seq in candidates]).mean(axis=1)
            reward.extend(scores[:-1] - scores[-1])
        return reward


def rate(epoch, step, steps_per_epoch, config):
    if epoch < config['hold_epochs']:
        return config['rate']
    span = max(1, (config['epochs'] - config['hold_epochs']) * steps_per_epoch - 1)
    phase = ((epoch - config['hold_epochs']) * steps_per_epoch + step) / span
    return config['floor'] + (config['rate'] - config['floor']) * (1 + math.cos(math.pi * phase)) / 2


@torch.no_grad()
def validate(dataset, model, feature, rows, words, device):
    model.eval()
    predictions = []
    for batch in feature.split(32 if dataset == 'levir' else 16):
        seq, _ = model.sample(batch.to(device))
        predictions.extend(decode(words, row) for row in seq.tolist())
    return metrics(dataset, rows, predictions)


def train_generator(args):
    initialize()
    config = profile(args.dataset)['generator']
    train_rows = corpus(args.dataset, 'train')
    val_rows = corpus(args.dataset, 'val')
    train_features = features_for(args.dataset, 'train', train_rows, args)
    val_features = features_for(args.dataset, 'val', val_rows, args)
    model, words = native_captioner(args.dataset, args.ce or args.visual, args.device)
    reward = Reward(train_rows, get_vocab(args.dataset))
    optimizer = torch.optim.Adam(model.parameters(), lr=config['rate'])
    best = None
    args.output.mkdir(parents=True, exist_ok=False)
    base = validate(args.dataset, model, val_features, val_rows, words, args.device)
    order_rng = torch.Generator()
    if args.dataset == 'levir':
        order_rng.set_state(torch.get_rng_state())
    else:
        order_rng.manual_seed(17)
        torch.manual_seed(17)
    steps = math.ceil(len(train_rows) / config['batch'])
    for epoch in range(config['epochs']):
        indices = torch.randperm(len(train_rows), generator=order_rng).tolist()
        total = 0.
        for step, begin in enumerate(range(0, len(indices), config['batch'])):
            group = indices[begin:begin + config['batch']]
            feature = train_features[group].to(args.device)
            model.eval()
            with torch.no_grad():
                greedy, _ = model.sample(feature)
            model.train()
            sampled, logp = model.sample(feature, method='sample', sample_n=config['samples'])
            advantage = logp.new_tensor(reward.advantages(sampled, greedy, group, config['samples']))
            selected = logp.gather(-1, sampled.unsqueeze(-1)).squeeze(-1)
            mask = torch.cat([torch.ones_like(sampled[:, :1], dtype=torch.bool), sampled[:, :-1].ne(0)], dim=1)
            loss = -(selected * mask * advantage[:, None]).sum() / mask.sum()
            if not torch.isfinite(loss):
                raise RuntimeError(f'Non-finite SCST loss at epoch {epoch + 1}, batch {step + 1}')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_value_(model.parameters(), .1)
            optimizer.param_groups[0]['lr'] = rate(epoch, step, steps, config)
            optimizer.step()
            total += float(loss.detach())
        values = validate(args.dataset, model, val_features, val_rows, words, args.device)
        print({'split': 'val', 'epoch': epoch + 1, 'loss': total / steps, 'metrics': values}, flush=True)
        if args.dataset == 'levir' and values['BLEU4'] < base['BLEU4']:
            continue
        if best is None or values['CIDEr'] > best:
            best = values['CIDEr']
            temporary = args.output / 'generator.tmp'
            torch.save({'epoch': epoch + 1, 'model': model.state_dict()}, temporary)
            os.replace(temporary, args.output / 'generator.pt')
            write(args.output / 'selection.json', {'dataset': args.dataset, 'split': 'val', 'epoch': epoch + 1, 'metrics': values})
    if best is None:
        torch.save({'epoch': 0, 'model': load_captioner(get_vocab(args.dataset), args.ce or args.visual, args.device).state_dict()},
                   args.output / 'generator.pt')
        write(args.output / 'selection.json', {'dataset': args.dataset, 'split': 'val', 'epoch': 0, 'metrics': base})
