# MicroGPT v2

A compact decoder-only Transformer trained from scratch with PyTorch. This educational project compares a manual-attention baseline with an updated architecture using tied embeddings, optimized causal attention, dropout and controlled initialization.

## Quick start (Windows PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe train.py
.venv\Scripts\python.exe generate.py --prompt "The " --tokens 200
.venv\Scripts\python.exe -m unittest discover -s tests -v
```

On Linux/macOS substitute `.venv/bin/python` for the Windows interpreter path.

## Architecture

UTF-8 bytes (256 possible tokens) -> token and learned positional embeddings -> pre-normalized causal attention and GELU feed-forward blocks -> layer normalization -> vocabulary logits. Input and output embeddings share weights in v2. Training uses AdamW, gradient clipping, warmup and cosine decay. Generation supports greedy decoding, temperature and top-k sampling. The best validation checkpoint and final checkpoint are saved separately.

## Reproduce the comparison

```bash
python train.py --architecture v1 --out runs-v1
python train.py --architecture v2 --out runs-v2
```

Both variants use the same byte tokenizer, corpus, training schedule, batch sequence, seed, context and fixed evaluation batches. The v1 baseline uses the original model architecture, not the original training pipeline. Results below are measured on CPU using PyTorch 2.10.0, 300 updates, seed 42.

| Architecture | Parameters | Final validation loss | Byte perplexity | Seconds |
|---|---:|---:|---:|---:|
| v1 | 136,576 | 1.5234 | 4.588 | 6.82 |
| v2 | 120,064 | 1.1941 | 3.301 | 9.30 |

Raw metrics and a generated sample are in `results/`. Eight unit tests cover causality, gradients, tied weights, context bounds and generation behavior. GitHub Actions runs the tests on pushes and pull requests.

## Limitations

The bundled corpus is synthetic, consisting of shuffled combinations of sentence templates. Validation holds out text, not entire grammatical patterns. This experiment measures learning on a narrow distribution, not general language ability. Only one seed was tested; architecture changes are bundled, so individual effects cannot be isolated. Timing is hardware dependent and includes evaluation and checkpointing. Byte-level perplexity is not directly comparable to subword perplexity. No KV cache or pretrained weights are used. Checkpoints are generated locally and excluded from Git. The license is intentionally left for the repository owner to choose.
