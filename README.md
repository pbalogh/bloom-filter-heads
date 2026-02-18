# Bloom Filter Heads in Transformer Attention

Code, data, and analysis scripts for:

> **The Anxiety of Influence: Bloom Filters in Transformer Attention Heads**  
> Peter Balogh

## Overview

We identify attention heads in GPT-2 and Pythia that function as membership testers — detecting whether a token has appeared previously in context. One head (L3H0 in GPT-2 small) quantitatively matches a Bloom filter, with capacity curves that decisively outperform competing models (ΔAIC > 11) and fitted hash function count within 5% of the theoretical optimum.

## Repository Structure

```
code/           Analysis scripts (Python)
data/           Stimulus sets and metadata
results/        Experimental results (JSON)
figures/        Generated figures
paper/          LaTeX source
```

## Key Experiments

| Script | Description |
|--------|-------------|
| `experiment1_bloom_signature.py` | Core Bloom filter signature detection |
| `experiment3_capacity.py` | Capacity curve measurement |
| `competing_model_fits.py` | EXP-1: Bloom vs. 4 competing models |
| `experiment6_duplicate_token_comparison.py` | EXP-3: Wang et al. IOI overlap test |
| `experiment_constant_length.py` | EXP-4: Sequence length confound control |
| `experiment_similarity_sweep.py` | Hash resolution profiles |
| `experiment5_ablation.py` | Ablation analysis |
| `multi_model_validation.py` | Cross-model generalization |

## Requirements

```
pip install torch transformers numpy scipy
```

Tested with Python 3.10+, PyTorch 2.0+, GPT-2 small/medium/large and Pythia-160M from HuggingFace.

## Data

- `data/sentence_frames.json` — 100 sentence triplets (hit/baseline/synonym conditions)
- `data/target_words_meta.json` — Target word metadata (POS, frequency, similarity probes)

## License

MIT
