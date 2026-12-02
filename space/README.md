---
title: Critique-then-Rerank Lab
emoji: 🛰️
colorFrom: green
colorTo: gray
sdk: docker
app_port: 7860
---

# Critique-then-Rerank · Inference Lab

Select one of four prepared LEVIR-CC image pairs and run Beam-15 generation, Stage 1 selection and (when eligible) Stage 2 on the GPU. Every run uses the original image identifier for option ordering and the released β = 0.12. There is no upload endpoint, stored user image, or replay fallback. Captions are returned in English. Imagery: [LEVIR-CC](https://github.com/Chen-Yang-Liu/RSICC).

## Prepare locally

From the project checkout run `python space/build_space.py ../ctr-space-bundle`. The destination must be new. The bundle includes only runtime code, notices, vocabulary, configuration and eight images; not weights, credentials, archived captions or evaluation scores. This does not publish anything. For a CPU layout preview run `python -m uvicorn app:app --port 7860` from the bundle with FastAPI and Uvicorn installed.

## Run on Hugging Face

Use the bundle as the root of a **Docker Space on dedicated NVIDIA hardware**, not a model card or ZeroGPU. Select a BF16-capable GPU with enough VRAM for the quantized Elephant model (e.g. A10G 24 GB or larger; confirm fit on the chosen hardware). Hardware selection and billing are separate from this code. The Docker build uses separate caption and judge Python environments as in the release. Model downloads happen at runtime; allow disk space for both Torch environments and the full Elephant snapshot. Repeated runs reuse downloaded files but reload each model to avoid holding both judges in VRAM.

- Add a read-only `HF_TOKEN` **Space secret** with access to `thirteen7/Critique-then-Rerank`, `baselabs/elephant-1` and any private visual-weight repository.
- Set `VISUAL_REPO` and `VISUAL_FILE` to an authorized, operator-controlled Hub copy of the upstream LEVIR `RSCaMa.pth`, or provide `VISUAL_PATH` pointing to the authorized local checkpoint. It is not redistributed. The WHU and Dubai visual weights are not substitutes.
- Set `CTR_REVISION` and `VISUAL_REVISION` to verified commit hashes for reproducibility (otherwise `main`). The Elephant revision is pinned. Keep tokens, caches and checkpoint files outside the bundle.
- Use a single web worker. A second overlapping request gets a busy response rather than a second model allocation. A first run may take several minutes. Missing GPU/configuration, unauthorized downloads and inference errors do not produce captions.
