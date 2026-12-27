# Exploratory pilot study

Code belonging to the exploratory pilot study, organized by pipeline stage:

- `collection/` — pilot chain generator (`generate_chains_vs.py` +
  `.ipynb`), pilot seed sentences (`exploratory_seeds/seed_sentences_50.json`),
  and the shard/embeddings machinery (`run_shard_*`, `launch_shards.py`,
  `monitor_shards.py`, `watchdog_shards.py`, `health_logger.py`,
  `run_vs_embeddings.py`, `process_vs_embeddings_worker.py`).
- `analysis/` — pilot descriptive analysis
  (`analysis_01_descriptives_exploratory.ipynb`) and post-hoc Sigma / stats
  export scripts (`write_stats_long.py`, `write_axis_csv.py`,
  `compute_sigma*.py`).
- `reporting/` — exploratory publication-output builders
  (`make_paper_outputs.py`, `make_slide_figures.py`), writing to
  `DATA_DIR/pub/`.

The retired pre-restructure tree is under `scripts/legacy/`.
