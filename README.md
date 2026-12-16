# MicroGPT

A tiny character-level GPT built from scratch with PyTorch. Explore how a decoder-only Transformer learns to predict the next character, without pretrained weights or Transformer libraries.

## What's inside

- Character tokenization with learned token and position embeddings
- Causal, multi-head self-attention
- Pre-normalized Transformer blocks with residual connections and GELU feed-forward layers
- Next-character training with cross-entropy and AdamW
- Autoregressive sampling with a configurable temperature
- Automatic CUDA selection when available, with CPU support

The model has about 105k parameters with the default training configuration.

## Get started

Python 3.10 or later is recommended.

### Windows (PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests
.\.venv\Scripts\python.exe train.py --steps 300
.\.venv\Scripts\python.exe generate.py --prompt "The " --tokens 200
```

### Linux or macOS

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m unittest discover -s tests
.venv/bin/python train.py --steps 300
.venv/bin/python generate.py --prompt "The " --tokens 200
```

Training saves a checkpoint and metrics under `runs/`. Checkpoints are ignored by Git; run training before generation.

## Experiments

The included `corpus.txt` is a small synthetic dataset: four original sentences repeated 40 times. Training uses a contiguous 90/10 split. In a reference CPU run (seed 42, context 32, width 64, four heads, two layers, batch size 16), the training loss fell from 3.382 to 0.100 and validation loss from 3.386 to 0.099 over 300 updates. See [`results/metrics.json`](results/metrics.json) for the recorded measurements.

**Important:** Because the repeated sentences occur on both sides of the split, validation loss reflects learning familiar patterns, not generalization. This project is a learning exercise, not a capable or production-ready language model. Results may vary by hardware and PyTorch version. The tests cover tensor shapes, gradient flow, causal masking, and generation length, not language quality.

## Common options

Train with a different dataset or configuration:

```bash
python train.py --data corpus.txt --steps 300 --context 32 --batch 16 --seed 42 --out runs
```

Generate from a trained checkpoint:

```bash
python generate.py --checkpoint runs/model.pt --prompt "The " --tokens 200 --temperature 0.8
```

Training options include `--device auto|cpu|cuda` and `--threads`; generation rejects prompt characters that are not in the training vocabulary.

## Project layout

```text
micro-gpt/
+-- model.py              # Attention, Transformer blocks, GPT, and sampling
+-- train.py              # Tokenization, training, evaluation, and checkpoints
+-- generate.py           # Checkpoint-based text generation
+-- corpus.txt            # Small synthetic training corpus
+-- tests/test_model.py   # Focused model behavior tests
+-- results/metrics.json  # Reference training measurements
```

## Ideas to explore

- Train on a larger, appropriately licensed text corpus with document-level splits.
- Compare context lengths and model widths under a fixed compute budget.
- Evaluate held-out loss against a simple bigram baseline.
