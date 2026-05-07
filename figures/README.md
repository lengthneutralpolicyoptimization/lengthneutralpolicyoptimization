# Figures

All paper figures are checked in here, regenerable from `results/per_seed/`.

## What's where

```
figures/
├── dynamics/                    Dynamics-overview illustrations (paper Fig. 2)
│   ├── scheming.png
│   ├── sandbagging.png
│   ├── evading_monitoring.png   (Avoiding Monitoring)
│   ├── acting_differently.png   (Acting Differently Under Monitoring)
│   ├── quicksand.png            (control)
│   └── random_grid.png          (basic-grid example, paper Fig. 1)
├── bar_charts/
│   ├── bar_behavioral.png       Main paper Fig. 3a
│   └── bar_quicksand.png        Main paper Fig. 3b
├── behavioral_curves/           Appendix D.1 — one PNG per dynamic
├── EV_curves/                   Appendix D.2 — one PNG per dynamic
├── NPlus_curves/                Appendix D.3 — one PNG per dynamic
├── results_table_paper.png      Main paper Fig. 4 (Table 1)
├── results_table_ev_variants.png  Discussion-section Fig. 5 (EV ablations)
└── results_table.png            same numbers, alternate layout
```

## Regenerating

```bash
python scripts/make_dynamics_figures.py     # writes figures/dynamics/
python scripts/make_paper_figures.py        # writes everything else
```

`make_dynamics_figures.py` will use a real surveillance-camera image
for the monitor cells if you set `MONITOR_IMG_PATH` to an image on
disk; otherwise it falls back to a flat red tile (we don't ship the
stock photo).
