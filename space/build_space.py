"""Stage only the files required by the Docker Space into a new directory."""
import argparse
import json
from pathlib import Path
import shutil


def build(target):
    source = Path(__file__).resolve().parent
    repo = source.parent
    target.mkdir(parents=True, exist_ok=False)
    for name in ('README.md', 'Dockerfile', 'app.py', 'worker.py', 'public'):
        path = source / name
        if path.is_dir():
            shutil.copytree(path, target / name)
        else:
            shutil.copy2(path, target / name)
    for name in ('caption', 'judge', 'vendor/OneJev', 'vendor/rscama', 'vendor/metrics/bleu',
                 'vendor/metrics/cider', 'vendor/metrics/rouge'):
        shutil.copytree(repo / name, target / name, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    for name in ('pipeline.py', 'setup_judge.py', 'requirements-caption.txt', 'requirements-judge.txt',
                 'requirements.txt', 'vendor/NOTICE.md', 'vendor/metrics/LICENSE', 'vendor/metrics/__init__.py',
                 'data/levir/config.json', 'data/levir/vocab.json'):
        (target / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(repo / name, target / name)
    images = target / 'public/images'
    images.mkdir()
    cases = []
    for item in json.loads((repo / 'docs/assets/data/site_data.json').read_text(encoding='utf-8'))['cases']:
        media = []
        for key in ('image_a', 'image_b'):
            image = repo / 'docs' / item[key]
            shutil.copy2(image, images / image.name)
            media.append('images/' + image.name)
        cases.append(dict(name=item['name'], en=item['tag_en'], zh=item['tag_zh'], media=media))
    (target / 'public/cases.json').write_text(json.dumps(cases, ensure_ascii=False), encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('target', type=Path)
    build(parser.parse_args().target)
