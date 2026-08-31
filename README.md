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

Per-class precision/recall/F1 and the class-size/F1 correlation analysis (Section V-A,
Table V) are computed inline in `01_baseline_experiments.py`'s output; see
`results/07_perclass_prf_and_correlation.json` for the saved numbers.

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
