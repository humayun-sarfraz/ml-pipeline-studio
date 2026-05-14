# Customization Guide

## Change Target Column

Update `configs/config.yaml`:
```yaml
dataset:
  target_column: your_new_target
```

## Switch to Regression

```yaml
problem:
  type: regression
```

Then enable regression models in `configs/model_config.yaml`.

## Add a New Model

1. Add to `src/models/train.py`:
   ```python
   from sklearn.svm import SVC
   CLASSIFIERS["svm"] = SVC
   ```

2. Add config in `configs/model_config.yaml`:
   ```yaml
   models:
     svm:
       enabled: true
       params:
         kernel: rbf
         probability: true
   ```

## Add Custom Feature Engineering

Edit `src/features/feature_engineering.py`:

```python
def add_my_features(df):
    df = df.copy()
    df["new_feature"] = df["col_a"] * df["col_b"]
    return df
```

Then call it from `engineer_features()`.

## Add MLflow Tracking

Set environment variables:
```
MLFLOW_ENABLED=true
MLFLOW_TRACKING_URI=http://localhost:5000
MLFLOW_EXPERIMENT_NAME=my-experiment
```

Add MLflow logging in `src/pipeline/training_pipeline.py`:
```python
import mlflow
mlflow.log_params(params)
mlflow.log_metrics(metrics)
mlflow.sklearn.log_model(pipeline, "model")
```

## Use PostgreSQL as Data Source

Replace `load_csv()` in `src/data/load_data.py`:
```python
import sqlalchemy
engine = sqlalchemy.create_engine(os.getenv("DATABASE_URL"))
df = pd.read_sql("SELECT * FROM customers", engine)
```
