# Training Guide

## Quick Start

```bash
pip install -r requirements.txt
python scripts/train_model.py
```

## Adding a New Dataset

1. Place your CSV file in `data/raw/`
2. Update `configs/config.yaml`:
   ```yaml
   dataset:
     path: data/raw/your_dataset.csv
     target_column: your_target
     id_columns:
       - id_column_name
   ```

## Configuring Models

Edit `configs/model_config.yaml` to enable/disable models and tune hyperparameters:

```yaml
models:
  random_forest:
    enabled: true
    params:
      n_estimators: 200
      max_depth: 10
```

## Training with Custom Config

```bash
python scripts/train_model.py --config configs/config.yaml --model-config configs/model_config.yaml
```

## What Happens During Training

1. Dataset is loaded and validated
2. Data is cleaned (duplicates removed, missing values handled)
3. Features are engineered (domain-specific)
4. Data is split into train/test sets
5. All enabled models are trained
6. Models are evaluated on the test set
7. Best model is selected by F1 score (classification) or RMSE (regression)
8. Best model pipeline and metadata are saved to `artifacts/`

## Artifacts

After training, you'll find:
- `artifacts/models/best_model.joblib` — Trained sklearn pipeline
- `artifacts/models/model_metadata.json` — Model info and metrics
- `artifacts/metrics/model_comparison.json` — All model scores
- `artifacts/metrics/<model>_metrics.json` — Per-model metrics
- `artifacts/reports/validation_report.json` — Dataset validation report

## Switching to Regression

Update `configs/config.yaml`:
```yaml
problem:
  type: regression
```

Enable regression models in `configs/model_config.yaml`:
```yaml
models:
  linear_regression:
    enabled: true
  random_forest_regressor:
    enabled: true
```
