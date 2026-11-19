# Ryu & Lewis (Fork)

This repository is a **fork** of the code accompanying the paper by Ryu & Lewis (*2025*). The original repository contains scripts for generating psycholinguistic metrics, running models, and reproducing the paper's figures.

**Additions in this fork:** `psycholinguistic-phenomena/extract_metrics.py`, `psycholinguistic-phenomena/plot_attention_aber_doch.ipynb`, and `psycholinguistic-phenomena/plot_surprisal_aber_doch.ipynb`. These additions support an exploratory analysis of German sentences containing *aber* and *doch*. The original analyses and reproduction instructions are retained below.

## Added analysis: *aber* vs. *doch*

### Setup

From the repository root, install the dependencies in a Python environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The extraction script uses a Hugging Face causal language model. Its default is `dbmdz/german-gpt2`; the model is downloaded on first use. 

### Input

Prepare a CSV file (for example, `psycholinguistic-phenomena/data/aber_doch_prepared.csv`) containing at least:

| Column | Description |
| --- | --- |
| `sentence` | Full input text supplied to the language model. |
| `critical_token` | Critical word or exact text span within `sentence` (e.g., `doch` or `aber`). It must occur exactly once in the sentence. |

Other columns are preserved in the output. The plotting notebooks are **specific to the *aber/doch* materials** and may require additional columns (in particular `statement` for identifying the first statement and its relative clause, and `item`/`condition` for some optional surprisal plots).

### Extract metrics

Run from the repository root:

```bash
python3 psycholinguistic-phenomena/extract_metrics.py \
  psycholinguistic-phenomena/data/aber_doch_prepared.csv
```

To choose another causal model or output directory:

```bash
python3 psycholinguistic-phenomena/extract_metrics.py \
  psycholinguistic-phenomena/data/aber_doch_prepared.csv \
  --model dbmdz/german-gpt2 \
  --output-dir psycholinguistic-phenomena/results
```

The default output directory is `psycholinguistic-phenomena/results`, **relative to the current working directory**. Run the command from the repository root as shown.

The script produces:

- `results/surprisal.csv` — surprisal (bits) for each model token, with character offsets and critical-subword labels.
- `results/attention.csv` — attention from the **last model subword of the critical span** to each token preceding the span, separately by layer and head; includes raw and context-normalized weights.
- `results/summary.csv` — critical-span surprisal and preceding-context attention entropy, separately by layer and head.

If the critical span contains multiple model subwords, surprisal is summed across them, but **attention is queried only from its last subword**. This version does not extract separate attention queries for every token of a multiword critical region.

### Plot results

Open these notebooks in Jupyter or VS Code and run all cells:

1. `psycholinguistic-phenomena/plot_surprisal_aber_doch.ipynb` — critical-word surprisal, condition comparisons, within-item contrasts, and token-level surprisal profiles. Reads `results/surprisal.csv`.
2. `psycholinguistic-phenomena/plot_attention_aber_doch.ipynb` — attention entropy at *aber/doch* (overall and by layer/head) and attention directed to the main versus embedded relative clause (overall and by layer/head). Reads `results/attention.csv`, `results/summary.csv`, and the input CSV.

For the attention notebook, the embedded clause is identified as the text **between the first two commas of the `statement` field**. The main clause comprises the remaining portions of that first statement. This rule is specific to the current stimuli and should be checked before applying it to other materials.

**Interpretation:** These are descriptive model-internal metrics, not direct measures of human processing. Attention entropy is normalized over preceding-context tokens; clause attention can be reported as raw mass, mean per target token, or share of attention to the two clauses. Changing the model requires rerunning extraction before plotting.