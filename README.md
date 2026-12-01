# CMP711 PPI Classification Project

This private repository is the home for the NLP course project on sentence-level protein-protein interaction classification with AIMed.

## Project files

Download `cmp711-ppi-aimed-starter.zip` from the repository and extract it. The archive preserves the project layout (`src/`, `notebooks/`, `results/`, and `output/pdf/`). It includes the AIMed inspection/baseline notebook, and a command-line baseline script.

## Current progress

- Selected the unified AIMed benchmark with official ten-fold splits.
- Downloaded and inspected fold 0 locally; raw corpus files are excluded from the archive and repository.
- Trained and evaluated the TF-IDF + Logistic Regression baseline on official fold 0.
- BioBERT fine-tuning and repeated evaluation over all folds are the next steps.

## Run after extracting the archive

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python src/train_baseline.py --fold 0
```

## Run baseline
```bash
for fold in {0..9}; do
  python src/train_baseline.py --fold "$fold"
done
```

Open `notebooks/01_aimed_exploration_baseline.ipynb` to inspect the corpus and reproduce the baseline interactively. The script/notebook download the fold files into `data/raw/aimed/` when missing.

Each example is one sentence and target protein pair. The corpus-provided `[E1]` and `[E2]` markers identify the pair; the output is its AIMed positive/negative annotation. This is classification of corpus annotations, not experimental verification of an interaction.

The fold-0 baseline uses TF-IDF word n-grams (1-2), `min_df=2`, sublinear term frequency, and Logistic Regression with balanced class weights. See [the preliminary report](output/pdf/report.pdf) for the results and limitations.
