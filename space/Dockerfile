FROM python:3.11-slim-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends build-essential && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements*.txt setup_judge.py ./
COPY vendor/OneJev/modeling_qwen3_5.py.reference vendor/OneJev/modeling_qwen3_5.py.reference
RUN python -m venv /opt/caption && python -m venv /opt/judge && \
    /opt/caption/bin/pip install --no-cache-dir torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu126 && \
    /opt/caption/bin/pip install --no-cache-dir -r requirements-caption.txt && \
    /opt/judge/bin/pip install --no-cache-dir torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128 && \
    /opt/judge/bin/pip install --no-cache-dir -r requirements-judge.txt && /opt/judge/bin/python setup_judge.py
RUN pip install --no-cache-dir fastapi==0.115.12 uvicorn==0.34.3 && useradd -m -u 1000 demo
COPY --chown=demo:demo . .
USER demo
ENV HOME=/home/demo HF_HOME=/home/demo/.cache/huggingface PYTHONUNBUFFERED=1
EXPOSE 7860
CMD ["uvicorn","app:app","--host","0.0.0.0","--port","7860","--workers","1"]
