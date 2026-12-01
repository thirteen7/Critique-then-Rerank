"""Build the paper's reference-free ranking prompts from candidate captions."""

import hashlib
import json
import re

from pipeline import next_stage, unchanged
from .event_reward_v7 import extract_caption

CHRONOLOGY = 'T1 is the earlier image: <image:1>\nT2 is the later image of the same location: <image:2>'
GENERAL = (
    'Given the bi-temporal remote sensing images, which of the following descriptions '
    'most accurately and correctly captures the actual land-cover change? '
    'Judge the object, temporal action, location, and whether change actually occurred. '
    'If all descriptions contain errors, select the one best supported by the images with the fewest unsupported claims.'
)
CHANGED = (
    'All listed captions describe a physical change between the earlier image T1 and '
    'the later image T2. Which caption most accurately and completely describes the '
    'visible changes, including the changed objects, temporal actions, and spatial '
    'relations? Prefer the caption with the fewest unsupported claims. Select one option.'
)


def signature(*values):
    raw = json.dumps(values, ensure_ascii=False, separators=(',', ':'))
    return hashlib.sha256(raw.encode('utf-8')).hexdigest()[:24]


def stage1_order(dataset, name, count):
    indices = range(count)
    if dataset == 'dubai':
        return sorted(indices, key=lambda index: signature('dubai-rank17', name, index))
    return list(indices)


def stage2_order(dataset, name, captions, templates):
    if dataset == 'dubai':
        return [index for index in stage1_order(dataset, name, len(captions))
                if captions[index].strip() and not unchanged(dataset, captions[index], templates)
                and not re.match(r'^(?:no changes?\b|nothing (?:has )?changed\b)', captions[index])]
    seen = set(templates)
    keep = []
    for index, text in enumerate(captions):
        if text in seen or (dataset == 'whu' and not text) or extract_caption(text)['state'] == 'unchanged':
            continue
        seen.add(text)
        keep.append(index)
    salt = 'exp1-pool-order-17' if dataset == 'levir' else 'whu-specialist-order-17'
    return sorted(keep, key=lambda index: signature(salt, name, index))


def question(dataset, row, captions, indices, stage):
    named = stage == 1 or dataset == 'dubai'
    prefix = 'caption' if named else 'item'
    mapping = {f'{prefix}_{position}': index for position, index in enumerate(indices, 1)}
    size = 50 if dataset == 'dubai' else 256
    return {
        'name': row['name'], 'task': 'beam_caption_choice', 'state': CHRONOLOGY,
        'question': {'type': 'choice', 'instructions': GENERAL if named else CHANGED,
                     'criteria': {label: captions[index] for label, index in mapping.items()}},
        'native_candidate_indices': mapping,
        'target': {label: 1 / len(indices) for label in mapping}, 'weight': 1.0,
        'media': [{'type': 'image', 'path': path, 'h': size, 'w': size} for path in row['media']],
    }


def stage1_questions(dataset, metadata, rows):
    for row in metadata:
        captions = rows[row['name']]['captions']
        yield question(dataset, row, captions, stage1_order(dataset, row['name'], len(captions)), 1)


def stage2_questions(dataset, metadata, rows, templates):
    for row in metadata:
        record = rows[row['name']]
        captions = record['captions']
        anchor = max(record['stage1'], key=lambda pair: pair[1])[0]
        _, routed = next_stage(dataset, captions, anchor, templates)
        indices = stage2_order(dataset, row['name'], captions, templates) if routed else []
        record['stage2'] = [[indices[0], 1.0]] if len(indices) == 1 else []
        if len(indices) > 1:
            yield question(dataset, row, captions, indices, 2)
