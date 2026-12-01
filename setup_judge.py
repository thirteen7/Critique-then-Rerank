"""Install the recorded Elephant Qwen3.5 implementation in the judge venv."""

import hashlib
import importlib.metadata
import importlib.util
from pathlib import Path
import shutil
import sys


def main():
    if importlib.metadata.version('transformers') != '5.19.0':
        raise SystemExit('This snapshot requires transformers==5.19.0.')
    spec = importlib.util.find_spec('transformers')
    destination = Path(spec.origin).parent / 'models/qwen3_5/modeling_qwen3_5.py'
    if sys.prefix == sys.base_prefix or not destination.resolve().is_relative_to(Path(sys.prefix).resolve()):
        raise SystemExit('Run setup_judge.py inside the dedicated judge virtual environment.')
    reference = Path(__file__).resolve().parent / 'vendor/OneJev/modeling_qwen3_5.py.reference'
    shutil.copyfile(reference, destination)
    if hashlib.sha256(reference.read_bytes()).digest() != hashlib.sha256(destination.read_bytes()).digest():
        raise OSError('The installed Qwen3.5 implementation failed verification.')
    print(f'Installed the archived Qwen3.5 implementation: {destination}')


if __name__ == '__main__':
    main()
