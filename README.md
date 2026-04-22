# Prosper or Perish — labeling pipeline

Parquet baseline → feature tables (Polars) + evaluator YAML.

## Setup

```powershell
cd C:\Development\ProsperOrPerishLabelingPipeline
uv sync
```

## Jupyter

```powershell
uv run jupyter lab
```

Use the project’s `.venv` interpreter or register a kernel:

```powershell
uv run python -m ipykernel install --user --name prosper-labeling --display-name "Python (prosper-labeling)"
```

## Package

Import from repo root (or after `uv sync` / editable install):

```python
from feature_generation import build_unique_feature_frame, load_feature_generator_config
```
