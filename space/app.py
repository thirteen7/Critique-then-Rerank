import json
import logging
import os
from pathlib import Path
import subprocess
import tempfile
import threading

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parent
PUBLIC = ROOT / 'public'
CASES = {item['name'] for item in json.loads((PUBLIC / 'cases.json').read_text(encoding='utf-8'))}
LOCK = threading.Lock()
app = FastAPI(docs_url=None, redoc_url=None)


def available():
    return bool(os.environ.get('VISUAL_REPO') or Path(os.environ.get('VISUAL_PATH') or '/nonexistent').is_file()) and all(
        Path(f'/opt/{env}/bin/python').is_file() for env in ('caption', 'judge')) and Path('/dev/nvidia0').exists()


@app.get('/api/status')
def status():
    return {'configured': available()}


@app.post('/api/run/{name}')
def run(name: str):
    if name not in CASES:
        raise HTTPException(404, 'Unknown case')
    if not available():
        raise HTTPException(503, 'GPU or visual checkpoint not configured')
    if not LOCK.acquire(blocking=False):
        raise HTTPException(429, 'GPU busy')
    try:
        with tempfile.TemporaryDirectory() as directory:
            for env, stage in [('caption', 'beam'), ('judge', 'judge')]:
                subprocess.run([f'/opt/{env}/bin/python', 'worker.py', stage, name, directory],
                               cwd=ROOT, check=True, timeout=900)
            return json.loads((Path(directory) / 'result.json').read_text(encoding='utf-8'))
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        logging.exception('Inference failed for %s', name)
        raise HTTPException(503, 'GPU inference failed') from error
    finally:
        LOCK.release()


app.mount('/', StaticFiles(directory=PUBLIC, html=True), name='demo')
