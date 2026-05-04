# Prosper or Perish — labeling pipeline

Parquet baseline → feature tables (Polars) + evaluator YAML.

## Setup

```powershell
cd C:\Development\ProsperOrPerishLabelingPipeline
uv sync
```

### Sync the `goods_labeler` package after git pull

`python -m goods_labeler` imports `goods_labeler` from your **venv** (`.venv\Lib\site-packages\goods_labeler`), which is populated when the project wheel is built. **Editing `goods_labeler/` in the repo does not update the venv by itself.** After pulling changes, reinstall the project package:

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

## Mod injector (MMR → EU5)

Package **`mod_injector`** rebuilds OpenSkill **MMR** from each good’s `*_ranking_runs.parquet`, **broadcasts** it to every baseline location via **`feature_hash`** (same hash → same MMR), applies configurable **scaling** to `productivity` in `[-1, 1]`, validates **raw_material** coverage, and writes the **Prosper or Perish Farming** per-location static modifiers (template under [`mod_templates/prosper_or_perish_farming/`](mod_templates/prosper_or_perish_farming)).

- **Config:** [`mod_injector_config.yaml`](mod_injector_config.yaml) at repo root — `mod_output_dir`, `template_dir`, `baseline_parquet`, `defaults.scale` (default `rank_uniform`). If **`goods`** is omitted, **`null`**, or **`[]`**, every subfolder of [`GoodsEvaluator/`](GoodsEvaluator) that contains `config.yaml` is loaded (sorted by folder name); `trade_good` is read from each YAML (else the folder name). Override with an explicit **`goods:`** list when you need per-good `enabled`, custom `evaluator_config` paths, or `scale` / `scale_args`. Optional **`goods_evaluator_root`** (default `GoodsEvaluator`) points at that directory relative to the config file.
- **CLI** (from repo root; use `uv sync` so `mod_injector` is installed):

```powershell
uv run python -m mod_injector --config mod_injector_config.yaml --dry-run
uv run python -m mod_injector --config mod_injector_config.yaml --goods fish
uv run python -m mod_injector --config mod_injector_config.yaml --scale min_max_linear
```

- **Notebook:** [`GoodsEvaluator/fish/mod_injector.ipynb`](GoodsEvaluator/fish/mod_injector.ipynb) — broadcast checks, MMR summaries by `super_region`, and scaling comparisons (run Jupyter with cwd = repo root).

**Tests:** `uv sync --extra dev` then `uv run pytest tests/mod_injector`.

## Package

Import from repo root (or after `uv sync` / editable install):

```python
from feature_generation import build_unique_feature_frame, load_feature_generator_config
```

## Per-good config (`location_features`)

Each goods evaluator YAML (e.g. [`GoodsEvaluator/fish/config.yaml`](GoodsEvaluator/fish/config.yaml)) includes:

- **`trade_good`** — short name for logs / leaderboard (e.g. `fish`, `wheat`).
- **`goods_data_dir`** — optional; if omitted, defaults to `../../goods_data/<trade_good>` (resolved next to the evaluator YAML).
- **`runs_filename`** — optional; if omitted, defaults to `<trade_good>_ranking_runs.parquet` under `goods_data_dir`. Existing evaluators (e.g. fish) may keep an explicit filename for resume compatibility.
- **`results_filename`** — optional; if omitted, defaults to `<trade_good>_labels.parquet`.
- **`location_features`** — one entry per column in `baseline_parquet`, using **original column names**. This must match the parquet schema exactly (extra/missing keys are errors).
- **`used: true|false`** — used columns are transformed, included in `feature_hash`, and shown to the LLM under **`label`**. Unused rows document inventory for the good.
- **Transforms** — categoricals map raw tokens to display strings (`values:`); booleans use `true_as` / `false_as`; numerics use `transform:` (`type: bucket | bin | passthrough`).
- **Dealbreakers** — optional per-good hard exclusions. Add top-level `dealbreaker_productivity` (default `-1.0`) and `dealbreaker_rules_csv: dealbreakers.csv`. The CSV is a firewall table with metadata columns `name,enabled,comment` followed by the used `location_features` columns (see `sync_dealbreaker_csv`). Per-rule productivity overrides are not supported in the CSV; use top-level `dealbreaker_productivity` only. Rows are ORed, filled feature cells in a row are ANDed, and blank cells mean "don't care". Dealbreaker combinations are removed from labeling/calibration pools, but the mod injector keeps those locations and writes the fixed productivity value.
- **`protect_existing_raw_good`** — default `true`. When enabled, any location whose baseline `raw_material` equals `trade_good` (case-insensitive) is **never** treated as a dealbreaker: it stays in the OpenSkill/labeling pool and is not forced to `dealbreaker_productivity` on export. This does **not** add `raw_material` to the LLM prompt unless you set `location_features.raw_material.used: true`. Set `protect_existing_raw_good: false` to restore strict dealbreaker behavior for vanilla raw-good rows.
- **`inject_scores_only_for_vanilla_raw_good`** — default `true`. After MMR broadcast and scaling, the mod injector and `scores_for_good` **clear** `mmr` / `mu` / `sigma` / `openskill_player` / `productivity` on every row except (1) dealbreaker-forced rows and (2) rows whose `raw_material` equals `trade_good`. Other locations keep the same `feature_hash` join for diagnostics but do not receive exported scores for that good. Set `inject_scores_only_for_vanilla_raw_good: false` to restore broadcasting scores to all rows sharing a hashed feature combination.
- **Hash stability** — `feature_hash` is `pl.struct(<used columns after transforms>).hash(seed=hash_seed)`. Changing transforms, labels of merged categoricals, or `hash_seed` changes hashes; existing OpenSkill Parquet under `goods_data_dir` may no longer match — use `reset_data: true` or a fresh `goods_data_dir`.

Create or sync the dealbreaker firewall table with the current config columns:

```powershell
uv run python scripts/scaffold_dealbreakers_csv.py GoodsEvaluator/coffee/config.yaml
```

Scaffold a starter file from the baseline parquet:

```powershell
uv run python scripts/scaffold_good_config.py base_data/locations_with_raw_material.parquet `
  -o GoodsEvaluator/wheat/config.yaml.new --trade-good wheat
```

Pass `--max-values N` if some string columns have huge cardinality (religion, province, …): values above this count are omitted from the scaffold with a comment.

## Goods labeler (OpenSkill + LLM)

Each **good** lives under `GoodsEvaluator/<good>/` with:

- **`config.yaml`** — `trade_good`, `location_features`, optional path keys (`goods_data_dir`, `baseline_parquet`, `runs_filename`, `results_filename`; see defaults above), `labeling_model_config`, optional `testing_config`.
- **`prompt.py`** — must define `system_message()` and `build_user_message(..., trade_good=...)` (see [`GoodsEvaluator/fish/prompt.py`](GoodsEvaluator/fish/prompt.py)).
- **Notebooks** — e.g. [`GoodsEvaluator/fish/prompt.ipynb`](GoodsEvaluator/fish/prompt.ipynb) previews the exact prompt via `goods_labeler.preview_prompt` without calling the LLM.

The shared runtime is the top-level package **`goods_labeler`**. It runs continuous ranking rounds: each round samples canonical tags (one per feature combination), shuffles them for the prompt, calls the LLM, and appends results to Parquet under `goods_data_dir` (see e.g. [`GoodsEvaluator/fish/config.yaml`](GoodsEvaluator/fish/config.yaml)).

**New good (recommended):** scaffold from an existing evaluator (defaults to copying `GoodsEvaluator/wheat`, else `fish`). There is no separate `copy` subcommand — use **`create-good`**, which copies the template folder with `shutil.copytree`. Any folder under `GoodsEvaluator/` that has a `config.yaml` can be used as `--from` (e.g. `coffee`, `wheat`).

```powershell
cd C:\Development\ProsperOrPerishLabelingPipeline
uv run python -m goods_labeler create-good --from wheat rice
uv run python -m goods_labeler create-good --from coffee fish
uv run python -m goods_labeler create-good --help
```

This copies `GoodsEvaluator/<template>/` → `GoodsEvaluator/<new>/`, sets `trade_good`, and drops explicit `goods_data_dir` / `runs_filename` / `results_filename` so paths follow `<trade_good>` automatically. Then edit **`location_features`** and **`prompt.py`** for the new good. Notebook cells use `GOODS_EVALUATOR_GOOD` / `GOODS_LABELER_CONFIG` when the Jupyter cwd is the repo root; see `goods_labeler.evaluator_discovery.resolve_evaluator_config_yaml`.

**Copy a folder manually:** duplicating `GoodsEvaluator/fish` still works: set `trade_good` and adjust `location_features` + `prompt.py`; path keys can be omitted and will use the same defaults as above. Optionally scaffold columns with `scripts/scaffold_good_config.py`.

**Run from the good folder** (so `./config.yaml` resolves):

```powershell
cd GoodsEvaluator\fish
uv run python -m goods_labeler
```

Or from anywhere with an explicit config:

```powershell
uv run python -m goods_labeler --config GoodsEvaluator\fish\config.yaml
```

You can also set **`GOODS_LABELER_CONFIG`** to a YAML path (handy in notebooks / CI).

**Entry point:** use **`python -m goods_labeler`** only. There is no **`labeling_fish`** (or similar) package module in this repo. If you have old commands such as `uv run python -m labeling_fish`, replace them with one of the `goods_labeler` invocations above (fish resolves `GoodsEvaluator/fish/config.yaml` when you `cd` there or pass `--config`).

**Resume without wiping data:** do not pass `--reset-data`, and keep `reset_data: false` in the YAML so startup does not delete `*.parquet` in the goods data folder.

### OpenSkill: what μ (mu), σ (sigma), and ord (ordinal) mean

Ratings use the **Plackett–Luce** model from [OpenSkill](https://openskill.me/). Each **player** is one canonical `location_tag` per unique **feature hash** (a fixed representative tag for that combination).

- **μ (mu)** — expected skill. Higher μ means the model believes that combination tends to rank **better** for the task in your `prompt.py` (e.g. more fish abundance for the fish good) when compared to others. It moves when new parseable rankings are applied.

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

### Calibration + adaptive prompt size (`n=` in the round line)

The LLM is the bottleneck. Prompt size **N** (how many options per ranking) is chosen between **`candidates_per_prompt_min`** and **`candidates_per_prompt_max`** in `labeling_model_config` (`GoodsEvaluator/fish/config.yaml`).

- The sampler first builds a candidate pool of up to **max** tags (uncertainty-first pair suggestions), then the controller sets the actual **N** and truncates to the first **N** tags.

#### One-time calibration (`--calibrate`)

Run a timed sweep that calls the real LLM on random subsets of a small calibration tag pool, logs trials to `calibration_runs.parquet`, and writes **`calibration.yaml`** under `goods_data_dir` (next to your ranking runs). Defaults come from optional **`calibration_config`** in the evaluator YAML (see `GoodsEvaluator/fish/config.yaml`).

```powershell
uv run python -m goods_labeler --config GoodsEvaluator\fish\config.yaml --calibrate
uv run python -m goods_labeler --config GoodsEvaluator\fish\config.yaml --calibrate --budget-seconds 1200 --calibration-pool-size 30
```

- **`--budget-seconds`**: wall-clock budget for the sweep (default `1200` or `calibration_config.budget_seconds`).
- **`--calibration-pool-size`**: how many canonical tags to sample into the calibration pool (default `30` or YAML `pool_size`; size must be at least the largest **N** you test).
- **`calibration_config.grid`**: list of prompt sizes **N** to measure during the sweep (default `[2, 4, 7, 10, 13, 17, 23, 30]` if omitted; clamped to `candidates_per_prompt_min` / `candidates_per_prompt_max`).
- **`--ignore-stale-calibration`**: use the existing `calibration.yaml` even when its **fingerprint** no longer matches the live evaluator (model name, temperature, `thinking_mode`, `max_tokens`, `hash_seed`, `location_features` content, `prompt.py` bytes, `n_min` / `n_max`). Production startup **refuses** to run on a stale fingerprint unless you pass this flag.

The artifact records per-**N** mean latency, **fidelity(N)** (how often within-prompt pairwise dominance agrees with an **N=2 anchor**: majority vote across many pairwise-only trials), **N=2 self-consistency** (the good’s 1v1 reliability ceiling), and a static **info-rate** curve:

`info_rate(N) = pairs_per_call(N) * fidelity(N)^alpha / latency(N)` with `pairs_per_call(N) = N*(N-1)/2` and default `alpha = 2` (`calibration_config.alpha`).

#### Production scheduler (after calibration)

When `calibration.yaml` is present and the fingerprint matches, each round picks **N** by maximising

`score(k) = pairs_per_call(k) * fidelity(k)^alpha * contention(k) / latency(k)`

over integer **k** in `[n_min, n_max]`, where **contention(k)** is the mean over unordered pairs in the top-**k** suggested tags of `(σ_a+σ_b)/(2·base_σ) · predict_draw` from Plackett–Luce (high σ + close skill → more value from extra pairs in one prompt). This is **threshold-free**: the same measured curve reacts to pool geometry as σ shrinks.

**`cold-start`** (unchanged): if **any** tag in the current candidate pool still has **default σ**, **N = min(max, pool size)** so each call activates the pool quickly.

Round logs show `n=…(calibrated, score=…, fid=…, cont=…)` when the calibrated path is active.

#### Currently done goods

Coffee and fish are under [`GoodsEvaluator/`](GoodsEvaluator); the mod injector picks them up automatically unless you override with an explicit `goods:` list in [`mod_injector_config.yaml`](mod_injector_config.yaml).


#### Legacy fallback (no calibration file)

If `calibration.yaml` is missing, the labeler prints a one-line hint and uses the older **upset-rate** controller in `goods_labeler/adaptive_n.py`: **`candidates_per_prompt`** is **n_initial** in **fallback** when there is not enough per-tag history; **adaptive** mode maps mean upset rate to **N** between min and max.

For implementation details, see `goods_labeler/calibration.py`, `goods_labeler/calibrated_adaptive_n.py`, `goods_labeler/adaptive_n.py`, and `goods_labeler/prepared.py`.


