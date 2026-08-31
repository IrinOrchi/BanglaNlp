# Class Imbalance in Regional Bangla Dialect Identification — Reproducibility Package

This repository contains the complete, self-contained code and result logs needed to
reproduce every number reported in *"Class Imbalance in Regional Bangla Dialect
Identification: A Benchmark Study with Interpretability Analysis"* (Irin Hoque Orchi).

## Data source

We use the [BanglaDial dataset](https://github.com/Mehraj-Hossain-Mahi/BanglaDial)
(Mahi et al., CC BY 4.0), obtained from its public GitHub mirror. This repository does
not redistribute the raw data; scripts below download/read it from that source.

## Setup

```bash
pip install -r requirements.txt
git clone https://github.com/Mehraj-Hossain-Mahi/BanglaDial.git
```

All scripts expect the BanglaDial CSV at the path configured at the top of each script
(`BanglaDial-main/BanglaDial_...csv` by default — adjust to your clone location).

## Scripts (run in this order to reproduce the paper end-to-end)

| Script | Produces | Paper section |
|---|---|---|
| `scripts/01_baseline_experiments.py` | Single 80/20-split baseline + imbalance-handling results | Table IV (secondary split), Fig. 2 |
| `scripts/02_cv_experiments.py` | 5-fold CV results for all 8 classifier×method configurations | Table IV (primary), Fig. 3 |
| `scripts/03_corrected_significance_test.py` | Nadeau-Bengio corrected + Benjamini-Hochberg FDR-corrected significance tests | Section V-B |
| `scripts/04_preprocessing_ablation.py` | Relaxed-filter preprocessing ablation | Section V-D |
| `scripts/05_hierarchical_classifier.py` | Hard-routing hierarchical classifier (initial version) | superseded by 06 |
| `scripts/06_hierarchical_oracle.py` | Hard-routing + oracle-routing hierarchical classifier, Stage-1 metrics, corrected significance | Section V-E, Tables VIII–IX |
| `scripts/07_perclass_correlation_and_scatter.py` | Per-class precision/recall/F1, class-size/F1 correlation, Fig. 3 scatter plot | Section V-A, Table V, Fig. 3 |

Run `07_perclass_correlation_and_scatter.py` after `01_baseline_experiments.py` has produced
`cleaned_final.csv` (the cleaned corpus with the fixed 80/20 split), since it reuses that
same split for a fair per-class breakdown.

All scripts use a fixed random seed (`RANDOM_STATE = 42`) for the train/test split and
all stochastic components (model fitting, SMOTE, random oversampling), so re-running
them should reproduce the numbers in `results/` exactly (up to floating-point/BLAS
nondeterminism across different hardware/library versions).

## Environment

```
scikit-learn==1.8.0
imbalanced-learn==0.14.2
pandas==3.0.2
numpy==2.4.4
scipy==1.17.1
```
See `requirements.txt` for exact pins.

## Reproducibility verification

Before packaging, every script in this repository was run end-to-end in a clean
directory containing only the raw BanglaDial CSV and these scripts (no leftover
files from development), in the order listed above, and every output was diffed
against the numbers reported in the paper. All matched exactly. This specifically
caught and fixed two classes of bugs prior to release: (1) hardcoded absolute
paths that only existed on the original development machine, and (2) a script
that depended on an intermediate file no other script produced. Neither remains.

## Results

Raw JSON output from each script is saved under `results/` and is what the paper's
tables and figures are generated from directly (no manual transcription).

## Paper

The camera-ready LaTeX source and compiled PDF are under `paper/`.

## License

Code in this repository is released under the MIT License (see `LICENSE`). The
BanglaDial dataset itself is CC BY 4.0 and is not redistributed here — see the
[original repository](https://github.com/Mehraj-Hossain-Mahi/BanglaDial) for the data
and its license terms.

## Citation

If you use this code, please cite the paper (see `paper/main.tex` for full bibliographic
details) and the original BanglaDial dataset (Mahi et al., 2025).
