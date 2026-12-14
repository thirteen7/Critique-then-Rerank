# Third-party components

- `rscama/`: [RSCaMa](https://github.com/Chen-Yang-Liu/RSCaMa), Apache-2.0; see `rscama/NOTICE.md`.
- `OneJev/`: inference and slot-training utilities from [OneJev](https://github.com/OmniJev/OneJev) at `81ce62f1597c91e46767d4d02d6ac2e18534fe94`, with the Elephant serving adaptations used in the recorded experiments. `modeling_qwen3_5.py.reference` is the patched Qwen3.5 model implementation from Transformers and retains its original Apache-2.0 notice.
- `metrics/` and `cider_reward/`: COCO caption evaluation and CIDEr-D reward implementations, with upstream licenses in their respective directories. METEOR 1.5 binaries and data retain their upstream terms.
