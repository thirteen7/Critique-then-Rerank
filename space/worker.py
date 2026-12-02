"""Single-case GPU inference in the release's separate caption and judge environments."""
import gc
import os
from pathlib import Path
import sys

from pipeline import ROOT, decision, next_stage, profile, read, write


def asset(repo, name, revision):
    from huggingface_hub import hf_hub_download
    return Path(hf_hub_download(repo_id=repo, filename=name, revision=revision))


def run(stage, name, work):
    import torch
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('A BF16-capable CUDA GPU is required.')
    media_root = ROOT / 'public'
    case = next(case for case in read(media_root / 'cases.json') if case['name'] == name)
    record = {'name': name, 'media': case['media']}
    repo = 'thirteen7/Critique-then-Rerank'
    revision = os.environ.get('CTR_REVISION', 'main')
    if stage == 'beam':
        from caption.runner import beam, image_features, initialize
        initialize()
        visual = Path(os.environ['VISUAL_PATH']) if os.environ.get('VISUAL_PATH') else asset(
            os.environ['VISUAL_REPO'], os.environ.get('VISUAL_FILE', 'RSCaMa.pth'), os.environ.get('VISUAL_REVISION', 'main'))
        features = image_features('levir', 'test', [record], media_root, visual, 'cuda')
        captions = beam('levir', features, asset(repo, 'weights/levir/generator.pt', revision), 'cuda')[0]
        write(work / 'beam.json', {'name': name, 'captions': captions})
        return
    from huggingface_hub import snapshot_download
    from judge.questions import stage1_questions, stage2_questions
    from judge.runner import load, score
    base = Path(snapshot_download('baselabs/elephant-1', revision='b3f8a93462fb1051a9de031e94a7ff380e254072'))
    config = profile('levir')
    row = read(work / 'beam.json')
    rows = {name: row}
    for number in (1, 2):
        questions = list(stage1_questions('levir', [record], rows) if number == 1 else
                         stage2_questions('levir', [record], rows, config['templates']))
        if not questions:
            continue
        folder = f'weights/levir/stage{number}'
        weights = Path(snapshot_download(repo, revision=revision, allow_patterns=[folder + '/*']))
        runtime, bundle = load('levir', number, base, media_root, weights / folder)
        row[f'stage{number}'] = score(runtime, bundle, questions)[name]
        del bundle
        gc.collect()
        torch.cuda.empty_cache()
    final = decision('levir', row, config['beta'], config['templates'])
    anchor = max(row['stage1'], key=lambda pair: pair[1])[0]
    _, changed = next_stage('levir', row['captions'], anchor, config['templates'])
    write(work / 'result.json', dict(case=name, captions=row['captions'], anchor=anchor, final=final,
                                     changed=changed, reranked=len(row['stage2']) > 1, beta=config['beta']))


if __name__ == '__main__':
    run(sys.argv[1], sys.argv[2], Path(sys.argv[3]))
