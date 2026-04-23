# Prosper or Perish — labeling pipeline

Parquet baseline → feature tables (Polars) + evaluator YAML.

## Setup

```powershell
cd C:\Development\ProsperOrPerishLabelingPipeline
uv sync
```

### Sync the `labeling_fish` package after git pull

`python -m labeling_fish` imports `labeling_fish` from your **venv** (`.venv\Lib\site-packages\labeling_fish`), which is populated when the project wheel is built. **Editing `GoodsEvaluator/fish/labeling_fish/` does not update the venv by itself.** After pulling changes, reinstall the project package:

```powershell
uv sync --reinstall-package prosper-or-perish-labeling-pipeline
```

If you see tracebacks pointing at old helpers (e.g. `_align_new_to_reference_schema` in `persist.py`) while the repo already has `_align_pair_for_append`, the venv is stale: run the command above.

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

## Fish labeling (OpenSkill + LLM)

The fish goods evaluator runs continuous ranking rounds: each round samples canonical tags (one per feature combination), shuffles them for the prompt, calls the LLM, and appends results to Parquet under `goods_data_dir` (see `GoodsEvaluator/fish/config.yaml`).

**Resume without wiping data:** run `uv run python -m labeling_fish` from the repo root (or `GoodsEvaluator/fish` if `config.yaml` is there). Do not pass `--reset-data`, and keep `reset_data: false` in the YAML so startup does not delete `*.parquet` in the goods data folder.

### OpenSkill: what μ (mu), σ (sigma), and ord (ordinal) mean

Ratings use the **Plackett–Luce** model from [OpenSkill](https://openskill.me/). Each **player** is one canonical `location_tag` per unique **feature hash** (a fixed representative tag for that combination).

- **μ (mu)** — expected skill. Higher μ means the model believes that combination tends to rank **better** (here: more fish abundance) when compared to others. It moves when new parseable rankings are applied.

- **σ (sigma)** — uncertainty (standard deviation of the skill belief). **High σ** = “we have not seen enough comparisons involving this tag yet” or the outcomes are still inconsistent. **Low σ** = the model is more confident about μ. Fresh players start at the library default (approximately μ = 25, σ = 25/3).

- **ord (ordinal)** — a single conservative number for sorting a leaderboard. With OpenSkill defaults it is **μ − 3σ** (same as `Rating.ordinal()`). **Higher ordinal = stronger estimated skill, penalizing uncertainty.** Two tags can have similar μ but different ord if one is still very uncertain (high σ pulls ord down).

- **MMR** in the CLI progress line is the same idea as ordinal here: **μ − 3σ** for the current top tag. Your analysis notebooks may call this “MMR” explicitly; the leaderboard prints `ord=`.

**How to read them cleanly:** use **ordinal** (or MMR) to order combinations from best to worst. Use **μ** to see where the mean belief sits before the uncertainty penalty. Use **σ** to see whether a rank is still noisy (σ still large) or stabilizing (σ shrinking). Early in a run, many tags share the default μ/σ, so ordinal clusters near zero until comparisons spread the distribution.

### CLI progress line: `sigma_median`, coverage, phase

Each round prints a compact **progress** line, for example:

`coverage=215/1287 (16.7%)  sigma_median=7.92/8.333 (reduced 4.9%)  phase=cold-start  top=SomeTag(mmr=1.23)`

- **coverage** — fraction of the OpenSkill pool that has **σ strictly below** the default prior σ (tags that have appeared in at least one applied ranking update). The second number is the total pool size (unique feature combinations).

- **sigma_median / base_sigma** — **median σ** across all players in the pool, shown next to **base σ** (default prior). This summarises “how uncertain is the typical player right now?” As the median drops, the pool is calibrating.

- **reduced X%** — `100 * (1 − median_σ / base_σ)`. Roughly “how much of the default uncertainty has the median player shed?” 0% at the start; rises as rankings accumulate.

- **phase** (`cold-start` vs `calibration`) — **pool-wide:** `cold-start` while **any** player is still at default σ (not everyone activated); `calibration` when every player has been updated at least once. This is **independent** of the per-prompt adaptive `n` mode below.

- **top=…(mmr=…)** — current best combination by ordinal on the full pool.

Periodic snapshots still print a full leaderboard (`ord`, `mu`, `sigma` per tag) and distribution stats (`at_default_prior`, `at_base_ordinal`, etc.).

### Adaptive prompt size (`n=` in the round line)

The LLM is the bottleneck. Prompt size **N** (how many options per ranking) is chosen between **`candidates_per_prompt_min`** and **`candidates_per_prompt_max`** in `labeling_model_config` (`GoodsEvaluator/fish/config.yaml`).

- The sampler first builds a candidate pool of up to **max** tags, then the controller sets the actual **N** and truncates to the first **N** tags.

- **`candidates_per_prompt`** is **n_initial**: used only in **fallback** when the controller does not yet have enough per-tag **upset-rate** history (see `adaptive_n.py`). It is **not** the default size while the system is still activating new tags.

**Three controller modes** (shown next to `n=` in the log):

1. **`cold-start`** — if **any** tag in the current candidate pool still has **default σ** (never updated in replayed history). Then **N = min(max, pool size)** so each call carries **as many options as allowed** and activates the pool quickly. That is why you often see **`n=11`** with **`cold-start`** even when `candidates_per_prompt` is 5.

2. **`fallback`** — everyone in the pool is activated, but fewer than the minimum number of tags have a defined upset rate (needs enough appearances in the rolling window). Then **N** is **`n_initial`**, clamped between min and max.

3. **`adaptive`** — enough history on the pool; **N** is interpolated from the mean **upset rate** (how often the LLM’s ordering disagreed with the current μ ordering on those tags). Low disagreement → **N** moves toward **max**; high disagreement → **N** moves toward **min** (focused pairwise prompts).

**Upset signal (summary):** over the last `adaptive_history_rounds` parseable runs, each ordered pair in the LLM ranking is checked against current μ: placing a lower-μ tag above a higher-μ tag counts as an upset. Per-tag rates need enough appearances before they drive **adaptive** mode.

For implementation details, see `GoodsEvaluator/fish/labeling_fish/adaptive_n.py` and `prepared.py`.
