# LLM Attention and At-Issueness

This fork of the Ryu & Lewis (2025) repository investigates whether LLM attention captures discourse salience and at-issueness in German sentences containing *aber* and *doch*, and whether it predicts human acceptability ratings.

The primary hypotheses (H1–H4) are preregistered on AsPredicted (#331220). The primary design is `V0_human_original`; other stimulus variants and models are exploratory or robustness analyses.

## Setup

From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install pandas numpy scipy matplotlib openpyxl torch transformers
Rscript -e 'install.packages(c("lme4", "lmerTest", "emmeans", "ggplot2"), repos="https://cloud.r-project.org")'
```

The default model is `dbmdz/german-gpt2`. Metric extraction uses CUDA if available.

## Data

Paths below are relative to `psycholinguistic-phenomena/`.

- `data/raw/aber_doch_design_variants/`: stimulus CSVs and original V0 Excel workbook (`items_gesamt_exp aber_doch_Listenverteilung.xlsx`).
- `data/raw/human_data/data_filtered_huege_14_12_2026.csv`: human acceptability ratings (V0).
- `data/preprocessed/aber_doch_design_variants/`: annotated stimuli.
- `data/metrics/aber_doch_design_variants/<variant>/<model>/`: extracted `surprisal.csv`, `attention.csv` and `summary.csv`.

## Pipeline

Run from the repository root:

```bash
cd psycholinguistic-phenomena
python scripts/01_preprocessing.py
python scripts/02_extract_metrics.py
```

Preprocessing annotates the discourse regions, particle positions and disambiguation onset. Extraction computes token surprisal, attention entropy and attention allocation to at-issue (AI) and not-at-issue (NAI) content across model layers and heads.

Both steps accept `--variant` to process a single design. Extraction also supports `--model`, `--device`, `--validate-only` and `--overwrite`.

### Preregistered analyses

```bash
python scripts/03_analysis_H1_H2.py
Rscript scripts/04_analysis_H3_H4.R
```

| Script | Analysis |
| --- | --- |
| `03_analysis_H1_H2.py` | H1: particle effect on attention entropy; H2: Particle × Discourse Region interaction in mean attention per token. Particle-free variants instead compare denial targets at the first post-slot word. Includes exploratory allocation comparisons. |
| `04_analysis_H3_H4.R` | Tests whether attention entropy and target allocation explain human ratings beyond experimental factors (H3), and vice versa (H4). Uses V0 only. |

Results: `results/attention_analysis_H1_H2_revised/` and `results/human_acceptability_H3_H4/`.

### Exploratory analyses

| Script | Analysis |
| --- | --- |
| `05_joint_attention.R` | Joint prediction of V0 ratings from entropy and target allocation; comparison of pronoun and particle query positions. |
| `06_particle_presence.R` | Effect of adding *aber* or *doch* on attention at the next shared word, using matched particle-present and particle-free variants. |
| `07_attention_timecourse.R` | Relative NAI attention preference for *aber* versus *doch* across annotated positions. |
| `08_attention_surprisal.R` | Condition differences and joint associations of attention, surprisal and human ratings in V0. |

Run any exploratory script independently, e.g.:

```bash
Rscript scripts/05_joint_attention.R
```

Scripts 03–08 require the extracted metrics but do not depend on one another. Only 04, 05 and 08 require human ratings; 06 and 07 require metrics from their respective stimulus variants. The R analyses use the model configured in `scripts/analysis_helpers.R`.

Shared functions are defined in `analysis_helpers.R` and `exploratory_helpers.R`. Exploratory results are saved under `results/exploratory/`.

Attention metrics are candidate proxies for discourse salience, not direct measures of human processing.
