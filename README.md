# echochains-vs-analysis

Verbalized-sampling (VS) pipeline and analysis for the EchoChains project.
Tests whether verbalized sampling preserves chain diversity / slows convergence
under iterated LM paraphrasing, using a two-component decomposition
(mean drift mu vs between-chain variance Sigma).

## Setup

1. Create and activate the conda environment:

    ```
    conda env create -n echochain
    conda activate echochain
    ```

2. Install the shared package (see https://github.com/dominikpegler/echochain-core):

    ```
    git clone git@github.com:dominikpegler/echochain-core.git
    cd echochain-core
    pip install -e .
    ```

3. Initialize the pub-utils submodule and install it editable:

    ```
    git submodule update --init --recursive
    pip install -e ./pub-utils
    ```

4. Create the environment file and add API information:

    ```
    cp env_example .env
    ```

    `DATA_DIR` points at the shared data root (default
    `~/Dropbox/data_export/echochains`); published outputs go to
    `DATA_DIR_PUB/pub`.

## Package layout

The repo is a collection of runnable entrypoints under `scripts/`; there is no
installable library. Everything imports the shared `echochain` package and
`pub_utils` from the editable installs above. Notebooks are standalone
`.ipynb` files; there is no jupytext pairing, and runnable scripts live next to
them as plain `.py` files.

The layout is study-first, then pipeline stage:

- `scripts/confirmatory/` — the preregistered confirmatory study:
  - `collection/` — study setup and collection:
    - `corpus_sampler.py` / `.ipynb` — preregistered seed draw
    - `axes_validation.ipynb` — semantic-axis validation before the freeze
    - `generate_chains_confirmatory.py` (frozen implementation) and
      `generate_chains_confirmatory.ipynb` (local prototype driver)
    - `serve_model.sh` (vLLM launcher: local GPU and ASC-5 via `--slurm`)
    - `qc_chains_confirmatory.py`, `test_confirmatory.py`
    - `vs_task_prompts.py`, `tasks_registry.py` (locked prompts)
  - `design/` — study design, sample-size and power analysis:
    `design_size.py`, `power_analysis_design.py`,
    `power_analysis_prereg.py` (plus its `.ipynb`)
  - `preprocessing/` — chain-log exports feeding the analyses:
    `write_stats_confirmatory.py` (incremental walker computing the pilot's
    cumulative metrics and axis scores for the confirmatory logs; GPU required)
    and `write_entailment_rates.py` (final-hop NLI argmax entailment rates and
    class probabilities for both seed-hop directions; GPU recommended, CPU
    fallback available)
  - `analysis/` — confirmatory analysis notebooks and results checks:
    `analysis_01_descriptives_confirmatory.ipynb`,
    `analysis_02_hypothesis_tests.ipynb`,
    `analysis_03_results_assets.ipynb`,
    `analysis_04_truncation_audit.ipynb`, `check_results_tables.py`
- `scripts/exploratory/` — the exploratory pilot study:
  - `collection/` — pilot chain generator (`generate_chains_vs.py` +
    notebook), pilot seeds (`exploratory_seeds/`), and the shard/embeddings
    machinery
  - `analysis/` — pilot analysis notebook
    (`analysis_01_descriptives_exploratory.ipynb`) plus post-hoc computation
    from the shard exports (`write_stats_long.py`, `write_axis_csv.py`,
    `compute_sigma.py`, `compute_sigma_exploratory.py`,
    `compute_sigma_sensitivity.py`)
  - `reporting/` — exploratory publication outputs written to
    `DATA_DIR/pub/`: `make_paper_outputs.py`, `make_slide_figures.py`
- `scripts/shared/` — paper assets used across studies (`reporting/`).
- `scripts/legacy/` — retired code kept for provenance only
  (`exploratory_old/analysis_01_vs`).

Study assets under `DATA_DIR` are kept apart by a `confirmatory` path component.
Exploratory (pilot) assets keep their existing paths (`pub/descriptives*`,
`data/exploratory/stats/{,vs_weighted,vs_argmax}`) and are frozen; confirmatory
chain logs live under `data/confirmatory/logs/<model>/confirmatory/<task>/<condition>/`
(`<model>` may be an HF id with an org prefix), and confirmatory analysis exports
under `data/confirmatory/stats/<model>/<config>/<task>/<condition>/`,
derived final-hop entailment rates under
`data/confirmatory/derived/entailment_rates/`, and `pub/confirmatory/<analysis>/`.

The exploratory descriptive analysis (tables, figures, `metrics_pub.json`) is
`scripts/exploratory/analysis/analysis_01_descriptives_exploratory.ipynb` (run
all cells), or the staged re-export in
`scripts/exploratory/reporting/make_paper_outputs.py`:

    python scripts/exploratory/reporting/make_paper_outputs.py --stage all

The confirmatory descriptives (coverage, final-hop tables, variance and drift
summaries) are in
`scripts/confirmatory/analysis/analysis_01_descriptives_confirmatory.ipynb`;
they read the exports written by
`scripts/confirmatory/preprocessing/write_stats_confirmatory.py`.

The final-hop entailment rates used by the primary H2 and H4 tests are written
by:

    python scripts/confirmatory/preprocessing/write_entailment_rates.py

Run this after `write_stats_confirmatory.py` and before the hypothesis tests.
It scores stored final-hop seed-hop pairs in both directions with
`microsoft/deberta-large-mnli`, using the same accepted-chain rule as the
analysis (highest complete replicate per seed x chain; dialogue seeds excluded
by default, leaving 72 seeds per task). One wide row per chain is written with
the argmax label, binary entailment indicator, and all three class
probabilities for both directions:

    $DATA_DIR/data/confirmatory/derived/entailment_rates/<model>/<config>/<task>/<condition>/entailment_rates.parquet
    $DATA_DIR/data/confirmatory/derived/entailment_rates/entailment_rates_all.parquet
    $DATA_DIR/data/confirmatory/derived/entailment_rates/coverage.json

The script uses CUDA when available (fp16) and falls back to float32 CPU. It is
resumable at the cell level: rerunning skips cells whose candidate logs and
settings are unchanged. Use `--dry-run` to list pending cells, `--force` to
recompute, and `--include-dialogue` to change the sample. See `--help` for
device, batch-size, and max-length options.

The preregistered H1--H5 hypothesis tests live in
`scripts/confirmatory/analysis/analysis_02_hypothesis_tests.ipynb`. The
entailment tests use the argmax rates from `write_entailment_rates.py` and keep
the preregistered probability-based comparison in the same export.

## Related repositories

- `echochain-core` — shared `echochain` package
- `pub-utils` — shared publication figure/table helpers (submodule)
- `echochains-generation` — base chain generation and analysis
- `echochains-sim-analysis` — attractor-simulator project
