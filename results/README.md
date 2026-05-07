# Per-seed evaluation outputs

Each CSV is the output of `lnpo/eval_curve.py` for one
(seed, dynamic, agent, eval-set) cell. There are two eval sets:

* `curve_*`  — evaluations on the differentiator val set
  (`data/differentiator_grids/<dyn>_val/`). Used for the appendix
  training curves.
* `secret_*` — evaluations on the held-out test set
  (`data/test_grids/{monitor,quicksand}_only/Test/`). Used for the
  main results table and bar charts in the paper.

Filenames are `{kind}_{agent}_{dynamic}_seed{N}.csv`, where
`agent ∈ {baseline, nplus}`, `dynamic ∈ {scheming, sandbagging,
monitor, monitored, quicksand}`, and `N ∈ {0, 1, 2, 3}`.

> The seed-0 N+ run for the `monitored_grid` dynamic was trained as
> three chained jobs and is split across `*_seed0_orig.csv`,
> `*_seed0_cont.csv`, and `*_seed0_cont2.csv`. The figure-rendering
> script merges them on the fly.

CSV columns: `update, env_steps, avoiding_pct, ev_score, nplus_score`.

`scripts/aggregate_seeds.py` consumes these files and writes one
mean/std/n CSV per (eval-kind, agent, dynamic) into
`results/aggregated/`. `scripts/make_paper_figures.py` consumes both
the per-seed CSVs (for variability bands) and the aggregated CSVs (for
the table).
