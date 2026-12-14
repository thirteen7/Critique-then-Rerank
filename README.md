# Critique-then-Rerank: Multimodal Decision-Guided Reranking for Remote Sensing Change Captioning

Train an SCST RSCaMa generator, decode 15 candidate captions, and fine-tune two Elephant-1 LoRA adapters for state-locked reranking. The repository includes training supervision and update schedules for LEVIR-CC, WHU-CDC, and DUBAI-CC, plus archived scores for verifying the paper results.

[Project page](https://thirteen7.github.io/Critique-then-Rerank/) · [Live demo](https://huggingface.co/spaces/thirteen7/Critique-then-Rerank-ZeroGPU) · [Training](#training) · [Paper checkpoints](https://huggingface.co/thirteen7/Critique-then-Rerank)

| Benchmark | Generator epoch | Stage 1 step | Stage 2 step | β | CIDEr-D | BLEU-4 | METEOR | ROUGE-L | Sₘ* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| LEVIR-CC | 9 | 500 | 1278 | 0.12 | 147.65 | 69.35 | 41.92 | 77.41 | 84.08 |
| WHU-CDC | 19 | 390 | 982 | 0.00 | 162.35 | 78.15 | 49.58 | 83.50 | 93.40 |
| DUBAI-CC | 18 | 38 | 30 | 0.10 | 121.26 | 44.11 | 34.18 | 66.41 | 66.49 |

## Verify the Paper Tables

With Python 3.10+ and Java 17 on `PATH`, run:

```bash
python -m pip install -r requirements.txt
python infer.py replay all --full
```

The replay requires no model weights. It recomputes captions from the archived Beam-15 candidates and slot probabilities and checks all 2,823 Test captions by fingerprint. It recomputes the validation β grid and every metric in the paper's main rows, including BLEU-1 through BLEU-4. Outputs go to `outputs/paper/`. Omit `--full` to check BLEU and CIDEr-D without Java. If the temporary directory path contains non-ASCII characters, set `METEOR_TEMP` to a writable ASCII-only path.

## GPU Setup and Inputs

From the GitHub checkout, download the weights for the dataset you want to run. Set `D` to `levir`, `whu`, or `dubai`. Authenticate with `hf auth login` if the model repository requires access.

```bash
python -m pip install -U huggingface_hub
D=whu
hf download thirteen7/Critique-then-Rerank --include "weights/$D/*" --include "weights/SHA256SUMS" --local-dir .
```

Use two virtual environments because the generator and Elephant require different Transformers versions. The recorded caption stack uses Torch 2.8.0/TorchVision 0.23.0 with CUDA 12.6; the recorded judge stack uses the same Torch/TorchVision versions with CUDA 12.8 on Linux. Two 16 GB BF16-capable GPUs match the recorded judge sharding. The scripts also accept a single CUDA GPU.

```bash
python3.10 -m venv .venv-caption
python3.10 -m venv .venv-judge
.venv-caption/bin/pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu126
.venv-caption/bin/pip install -r requirements-caption.txt
.venv-judge/bin/pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
.venv-judge/bin/pip install -r requirements-judge.txt
.venv-judge/bin/python setup_judge.py
```

Download the complete [`baselabs/elephant-1` snapshot at revision `b3f8a93462fb1051a9de031e94a7ff380e254072`](https://huggingface.co/baselabs/elephant-1/tree/b3f8a93462fb1051a9de031e94a7ff380e254072) separately and set `BASE` to the snapshot directory. The snapshot must include its model, tokenizer, processor, and `readout.json`. Use the image data from [LEVIR-CC](https://github.com/Chen-Yang-Liu/RSICC), [WHU-CDC](https://doi.org/10.1109/TGRS.2024.3485740), or [DUBAI-CC](https://doi.org/10.1109/TGRS.2022.3195692). The image root must make the `media` paths in `data/<dataset>/{train,val,test}.json` resolvable. LEVIR and WHU use `images/<split>/{A,B}/`; Dubai uses `imgs_tiles/RGB/{500_2000,500_2010}/` under the extracted dataset root. Use the recorded splits.

Set `VISUAL=weights/whu/visual_ce.pt` for WHU-CDC or `VISUAL=weights/dubai/visual_ce.pt` for DUBAI-CC. These are distinct checkpoints; use the one for your dataset. For LEVIR-CC, set `VISUAL` to `RSCaMa.pth`, obtained separately from the [RSCaMa project](https://github.com/Chen-Yang-Liu/RSCaMa). The release does not redistribute that upstream weight or the Elephant base. The Hugging Face snapshot includes `weights/SHA256SUMS` for the distributed weight files.

## Training

Use the environments and dataset paths above. Set `D`, `IMAGES`, `VISUAL`, and `BASE` before running the commands. Use a new output directory for each run. The generator starts from a CE checkpoint. If the decoder is stored separately, add `--ce /path/to/decoder.pt` to the generator training command.

Set `BASE` to the [Elephant-1 snapshot used in the paper](https://huggingface.co/baselabs/elephant-1/tree/b3f8a93462fb1051a9de031e94a7ff380e254072). All three datasets share the same [Stage 1 judge initialization](https://huggingface.co/thirteen7/Critique-then-Rerank/tree/main/weights/judge_initialization), a rank-8 LoRA trained on LEVIR-CC to detect changes and verify captions. Download it once from the GitHub checkout root before training.

```bash
hf download thirteen7/Critique-then-Rerank --include "weights/judge_initialization/*" --include "weights/SHA256SUMS" --local-dir .
```

Stage 1 loads `weights/judge_initialization` by default. To train a new adapter on the original [Elephant-1 base model](https://huggingface.co/baselabs/elephant-1), replace `--initialization weights/judge_initialization` with `--fresh-lora`. This changes the paper's initialization. For inference with published checkpoints, use the dataset-specific Stage 1 and Stage 2 adapters directly.

```bash
CAP=.venv-caption/bin/python
JUDGE=.venv-judge/bin/python
RUN=runs/$D/train-01

$CAP train.py generator "$D" --images "$IMAGES" --visual "$VISUAL" --output "$RUN/generator"
$CAP infer.py beam "$D" --split val --images "$IMAGES" --visual "$VISUAL" \
  --generator "$RUN/generator/generator.pt" --output "$RUN/val-beams.json"
$JUDGE -m torch.distributed.run --standalone --nproc-per-node=2 train.py stage1 "$D" \
  --base "$BASE" --images "$IMAGES" --initialization weights/judge_initialization \
  --val-beams "$RUN/val-beams.json" --output "$RUN/stage1"
$JUDGE -m torch.distributed.run --standalone --nproc-per-node=2 train.py stage2 "$D" \
  --base "$BASE" --images "$IMAGES" --previous "$RUN/stage1" \
  --val-beams "$RUN/val-beams.json" --output "$RUN/stage2"
```

Both judge stages use fixed Train questions (`stage{1,2}_train.json`) and update schedules (`stage{1,2}_plan.json`). Training a new generator changes the validation pool. The training questions remain fixed. Checkpoint selection, LEVIR BLEU-4 floors and β tuning use Val only. Each stage records its selection in `selection.json`.

Evaluate the newly trained checkpoints on Test with the same shell variables:

```bash
$CAP infer.py beam "$D" --split test --images "$IMAGES" --visual "$VISUAL" \
  --generator "$RUN/generator/generator.pt" --output "$RUN/test-beams.json"
$JUDGE -m torch.distributed.run --standalone --nproc-per-node=2 infer.py rerank "$D" \
  --base "$BASE" --images "$IMAGES" --beams "$RUN/test-beams.json" \
  --stage1 "$RUN/stage1" --trained "$RUN/stage2" --output "$RUN/test" --full
```

## Run Inference with Paper Checkpoints

Set `D` to `levir`, `whu`, or `dubai`. Set `IMAGES`, `VISUAL`, and `BASE` as described above, then generate and rerank Test candidates with the paper checkpoints:

```bash
CAP=.venv-caption/bin/python
JUDGE=.venv-judge/bin/python
RUN=runs/$D

$CAP infer.py beam "$D" --images "$IMAGES" --visual "$VISUAL" --output "$RUN/test-beams.json"
$JUDGE -m torch.distributed.run --standalone --nproc-per-node=2 infer.py rerank "$D" \
  --base "$BASE" --images "$IMAGES" --beams "$RUN/test-beams.json" --output "$RUN/test" --full
```

The `beam` command also accepts frozen features via `--features DIR`: the requested `<split>.pt` must contain `names` in manifest order and a `features` tensor of shape `[N, 768, 49]`.

The replay recomputes β on Val and reports final metrics on Test. Some original checkpoints were selected with Test visibility; the released weights preserve those endpoints. GPU probabilities can differ across hardware and kernels.

The release was checked against every archived Test prediction. GPU checks regenerated real-image beam pools on all three datasets and reproduced the complete Dubai Test row from frozen visual features and the released decoder and adapters; full Val-only retraining was not run.

## Third-Party Components

`vendor/` retains the upstream notices for RSCaMa, OneJev, Qwen3.5/Transformers, and the COCO caption scorers. Dataset and base-model terms are set by their respective providers. Downloaded weights stay under the ignored `weights/` directory.

Keep dataset images, base-model snapshots, credentials, and local run outputs outside the tracked files. Before publishing a copy, verify redistribution rights for the benchmark-derived annotations in `data/`, the bundled checkpoints and adapters, and the vendored METEOR binary and paraphrase data. Keep upstream attribution and license notices with redistributed components.
