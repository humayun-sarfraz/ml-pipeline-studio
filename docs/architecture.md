# Architecture

## Pipeline Flow

```
Raw Data → Validation → Cleaning → Feature Engineering → Preprocessing → Train/Test Split → Model Training → Evaluation → Comparison → Save Best Model → API Serving
```

## Components

### Data Layer (`src/data/`)
- **load_data.py** — Loads CSV datasets into DataFrames
- **validate_data.py** — Validates schema, target column, missing values, duplicates
- **clean_data.py** — Removes duplicates, handles missing values, normalizes columns
- **split_data.py** — Stratified train/test split

### Feature Layer (`src/features/`)
- **feature_engineering.py** — Domain-specific feature creation (e.g., charges_per_tenure)
- **preprocessing.py** — sklearn ColumnTransformer with numeric scaling and categorical encoding

### Model Layer (`src/models/`)
- **train.py** — Trains multiple models using sklearn Pipelines (preprocessor + estimator)
- **evaluate.py** — Computes classification/regression metrics
- **compare.py** — Selects best model by configurable metric
- **save_model.py** — Persists model pipeline + metadata via joblib
- **load_model.py** — Loads saved artifacts

### Pipeline Layer (`src/pipeline/`)
- **training_pipeline.py** — Orchestrates the full training workflow
- **prediction_pipeline.py** — Loads model and serves predictions

### API Layer (`api/`)
- **main.py** — FastAPI app with /health, /model/info, /predict, /predict/batch, /train
- **schemas.py** — Pydantic request/response models
- **services.py** — Service layer managing model lifecycle

### Configuration (`configs/`)
- **config.yaml** — Dataset, split, preprocessing, artifact settings
- **model_config.yaml** — Model hyperparameters and enabled flags

## Key Design Decisions

1. **sklearn Pipeline** — Preprocessor and model are saved together, ensuring consistent transformations at prediction time
2. **YAML Configuration** — No hardcoded paths or parameters in training logic
3. **Modular Structure** — Each component is independently testable and replaceable
4. **Generic Design** — Supports classification and regression by swapping config values
