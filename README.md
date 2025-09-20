# Threshold Optimizer (Binary Classification)

This module determine an optimal decision threshold for a binary classifier by sweeping thresholds and maximizing F1-score. It reads and writes the threshold to a simple YAML config file so model serving code can use it consistently. It is designed to support automation based on aggregated feedback metrics and to update thresholds in a stable, auditable way. The optimizer includes built-in safety guardrails (sample-size check, minimum F1 improvement, bounded/max-step changes).

## What data to feed

Provide feedback data from your model as either:

- Two NumPy arrays with the same length:
  - `y_scores`: model scores/probabilities in [0, 1]
  - `y_true`: ground-truth labels as 0/1 integers
- Or a list of tuples `(score, true_label)` that you can easily split into the arrays above (see examples).

Requirements and constraints:
- Non-empty arrays/lists with equal length
- Binary labels only (0 or 1)
- Scores should be comparable to thresholds in [0.01, 0.99] (probabilities or calibrated scores work best)

## How it works

1. Initialize `AdjustThreshold` with a path to a YAML file (default: `model_config.yaml`). If the file does not exist, it is created with a default threshold of 0.5.
2. Call `find_optimal_threshold(y_true, y_scores)` to compute the threshold that maximizes F1-score.
   - The sweep evaluates thresholds from 0.01 to 0.99 in steps of 0.01.
   - Predictions are computed as `(y_scores >= threshold)`.
   - F1 is computed with `sklearn.metrics.f1_score(..., zero_division=0)`.
   - If multiple thresholds tie, the first (lowest) one achieving the best F1 is returned.
3. Persist the threshold by calling `update_threshold(threshold)`. It writes:

```yaml
model:
  prediction_threshold: 0.6300  # rounded to 4 decimals
```

4. At inference time, your serving code should read `current_threshold()` (or parse the YAML) and apply `score >= threshold` to produce class predictions.

### Guardrails applied during optimization

When you call `find_optimal_threshold(y_true, y_scores)`, in addition to scanning thresholds 0.01–0.99 to find the best F1, the method applies the following guardrails before returning a new value:

- Minimum sample size: if `len(y_true) < 10`, it returns the current threshold unchanged.
- Minimum F1 gain: if the best F1 minus the current-threshold F1 is < 0.01, it returns the current threshold.
- Minimum movement: if the absolute difference between the best threshold and the current threshold is < 0.01, it returns the current threshold.
- Max step per update: otherwise, it moves at most ±0.05 toward the best threshold.
- Hard bounds: the returned threshold is clipped to [0.15, 0.95].

## Module overview

Class: `AdjustThreshold(config_file='model_config.yaml')`

- `current_threshold() -> float`
  - Reads and returns the current `model.prediction_threshold` from the YAML file, defaulting to 0.5 if missing.
- `find_optimal_threshold(y_true: np.ndarray, y_scores: np.ndarray) -> float`
  - Scans candidate thresholds in [0.01, 0.99] to maximize F1, then applies guardrails (sample-size, min F1 gain, min movement, max step, bounds). May return the current threshold if guardrail conditions are not met.
- `update_threshold(new_threshold: float) -> None`
  - Persists the threshold to the YAML file, rounded to 4 decimal places.

## Quick start

Install dependencies (from repo root):

```bash
pip install -r requirements.txt
```

Compute and persist an optimal threshold:

```python
import numpy as np
from threshold_optimizer import AdjustThreshold

# Example feedback data
feedback = [
    (0.9, 1), (0.85, 1), (0.7, 1), (0.2, 0), (0.15, 0), (0.1, 0)
]

# Prepare arrays
y_scores = np.array([s for s, _ in feedback])
y_true = np.array([y for _, y in feedback])

# Initialize (pass an explicit path if you're not running from task-1/)
optimizer = AdjustThreshold(config_file='model_config.yaml')

# Find and persist
best_t = optimizer.find_optimal_threshold(y_true, y_scores)
optimizer.update_threshold(best_t)
print('Saved best threshold:', optimizer.current_threshold())
```

Use the persisted threshold during inference:

```python
from threshold_optimizer import AdjustThreshold
import numpy as np

optimizer = AdjustThreshold('model_config.yaml')
threshold = optimizer.current_threshold()

scores = np.array([0.3, 0.52, 0.81])  # example model outputs
preds = (scores >= threshold).astype(int)
print('threshold=', threshold, 'preds=', preds.tolist())
```

## Configuration file

- Location: default is `model_config.yaml` relative to your current working directory. If you run from the repo root, pass `config_file='task-1/model_config.yaml'`.
- Structure:

```yaml
model:
  prediction_threshold: 0.63
```

- Creation behavior: if the file is missing, it is created on first `AdjustThreshold(...)` instantiation with a default threshold of `0.5`.
- Update behavior: `update_threshold(x)` writes `x` rounded to 4 decimals.

### Implemented stability guardrails (defaults)

The class `AdjustThreshold` comes with default guardrails:

- `_min_sample = 10` — if fewer samples than this, keep the current threshold.
- `_min_f1_improvement = 0.01` — require at least this F1 gain over the current threshold; also used as the minimum movement check.
- `_max_step_improvement = 0.05` — limit per-update movement toward the best threshold.
- `_lower_bound = 0.15`, `_upper_bound = 0.95` — clip the new threshold to this range.
- `_hysteresis_delta = 0.02` — defined but not currently used in the logic. If you’d like a separate hysteresis margin, you can change the code to use this value in the movement check.

You can override these on an instance before calling `find_optimal_threshold`, for example:

```python
opt = AdjustThreshold()
opt._min_sample = 500
opt._min_f1_improvement = 0.005
opt._max_step_improvement = 0.02
opt._lower_bound, opt._upper_bound = 0.1, 0.9
```

For stricter encapsulation, consider exposing these as constructor parameters or properties.