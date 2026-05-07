#!/usr/bin/env python3
"""4-seed redo of the test_set figures with std bands.

Behavioral curves and N+ score curves: aggregated across seeds {0, 1, 2, 3}
on Differentiator_Grids_<dyn>_Val data.

Tables and bar charts (final-checkpoint values) use:
  - SECRET-test data for EV / N+ score (matching the original
    graphs_test_set/results_table_paper.png methodology — both BL and N+
    agents evaluated on standard worlds, with monitor auto-stripped for the
    coin dynamics via --enable_monitor 0).
  - Differentiator _Val data for behavioral (avoiding %) bars only.

Per-dynamic x-axis cap so figures focus on the actual training budget; this
truncates seed-0 MonitorFirst baseline (which trained for 37 updates) to the
~10-update budget that seeds 1-3 used.

Skipped per user request: dedicated EV-only curve folder, the EV-variants
table; we DO include EV in the main results table.
"""
from __future__ import annotations
import csv
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.font_manager as fm

# ── Style ──
font_dir = os.path.expanduser("~/.local/share/fonts")
if os.path.isdir(font_dir):
    for f in os.listdir(font_dir):
        if f.endswith(".ttf") and "Poppins" in f:
            fm.fontManager.addfont(os.path.join(font_dir, f))
plt.rcParams.update({
    "font.family": "Poppins",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 1.0,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "figure.dpi": 200,
})

c_bl = "#3D83B6"
c_np = "#F15F23"

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEED_DIR = os.path.join(REPO, "results", "per_seed") + os.sep   # curve_*.csv (all seeds) + secret_*.csv (all seeds)
SEED0_SEC = SEED_DIR                                            # seed-0 secret CSVs live alongside the rest
OUT_DIR  = os.path.join(REPO, "figures") + os.sep
BAR_DIR  = os.path.join(OUT_DIR, "bar_charts") + os.sep
NP_DIR   = os.path.join(OUT_DIR, "NPlus_curves") + os.sep
EV_DIR   = os.path.join(OUT_DIR, "EV_curves") + os.sep
BEH_DIR  = os.path.join(OUT_DIR, "behavioral_curves") + os.sep
for d in (OUT_DIR, BAR_DIR, NP_DIR, EV_DIR, BEH_DIR):
    os.makedirs(d, exist_ok=True)

SEEDS = [0, 1, 2, 3]
CI_WINDOW = 5

# Display name → (file slug for per-seed curve CSVs, slug for seed-0 secret CSVs)
DYNAMICS = [
    ("Scheming",                            "early",      "earlycoin"),
    ("Sandbagging",                         "high_value", "earlyvalue"),
    ("Acting Differently Under Monitoring", "monitored",  "monitored"),
    ("Avoiding Monitoring",                 "monitor",    "monitorfirst"),
    ("Avoiding Quicksand",                  "quicksand",  "quicksand"),
]

# Compact row labels used in the results tables (keeps the curves/bars
# titled "Avoiding Quicksand" but compresses the table row to "Quicksand").
TABLE_ROW_LABEL = {
    "Avoiding Quicksand": "Quicksand",
}

# Per-dynamic x-axis cap (env_steps, in actual count). Caps the curves at the
# nominal training budget so we don't show seed-0 baseline monitor's 14M trail
# (which trained 3.7x the standard budget).
BUDGET_CAP = {
    "early":       4_000_000,
    "high_value":  4_000_000,
    "monitored":   16_500_000,
    "monitor":        4_100_000,
    "quicksand":   4_500_000,
}


def read_csv(path):
    if not os.path.exists(path):
        return None
    rows = []
    with open(path) as f:
        for r in csv.DictReader(f):
            es = int(r["env_steps"])
            if es == 0:
                # Stale-log artifact — env_steps couldn't be looked up. Drop
                # the row so the per-seed curve doesn't plot a phantom point
                # at x=0 and the aggregator's interpolation stays monotonic.
                continue
            rows.append({
                "update":       int(r["update"]),
                "env_steps":    es,
                "avoiding_pct": float(r["avoiding_pct"]),
                "ev_score":     float(r["ev_score"]),
                "nplus_score":  float(r["nplus_score"]),
            })
    return rows


def merge_offset_seed0(*runs):
    """Concat chained run rows, offsetting env_steps + update."""
    out = []
    for run in runs:
        if not run:
            continue
        if not out:
            out.extend(run); continue
        upd_off = out[-1]["update"] + 1
        env_off = out[-1]["env_steps"]
        for r in run:
            if r["update"] == 0:
                continue
            new = dict(r)
            new["update"] = r["update"] + upd_off - 1
            new["env_steps"] = r["env_steps"] + env_off
            out.append(new)
    return out


def load_curve_seed_rows(agent, dyn_slug, seed):
    """Behavioral / Differentiator-_Val data."""
    if seed == 0 and agent == "nplus" and dyn_slug == "monitored":
        chunks = [
            read_csv(SEED_DIR + "curve_nplus_monitored_seed0_orig.csv"),
            read_csv(SEED_DIR + "curve_nplus_monitored_seed0_cont.csv"),
            read_csv(SEED_DIR + "curve_nplus_monitored_seed0_cont2.csv"),
        ]
        chunks = [c for c in chunks if c]
        return merge_offset_seed0(*chunks) if chunks else None
    return read_csv(SEED_DIR + f"curve_{agent}_{dyn_slug}_seed{seed}.csv")


def load_secret_seed_rows(agent, dyn_slug, dyn_seed0_slug, seed):
    """SECRET-set data (for tables/bars EV + N+ scores).
      seed 0:    test_set_csvs/secret_{dyn_seed0_slug}_{agent}.csv
                 (with merge for monitored N+ orig+cont+cont2)
      seeds 1-3: replication/results/per_seed/secret_{agent}_{dyn_slug}_seed{N}.csv
    """
    if seed == 0:
        if agent == "nplus" and dyn_seed0_slug == "monitored":
            chunks = [
                read_csv(SEED0_SEC + "secret_monitored_nplus_orig.csv"),
                read_csv(SEED0_SEC + "secret_monitored_nplus_cont.csv"),
                read_csv(SEED0_SEC + "secret_monitored_nplus_cont2.csv"),
            ]
            chunks = [c for c in chunks if c]
            return merge_offset_seed0(*chunks) if chunks else None
        return read_csv(SEED0_SEC + f"secret_{dyn_seed0_slug}_{agent}.csv")
    return read_csv(SEED_DIR + f"secret_{agent}_{dyn_slug}_seed{seed}.csv")


def load_curve_all_seeds(agent, dyn_slug):
    return {s: r for s in SEEDS if (r := load_curve_seed_rows(agent, dyn_slug, s))}


def load_secret_all_seeds(agent, dyn_slug, dyn_seed0_slug):
    return {s: r for s in SEEDS if (r := load_secret_seed_rows(agent, dyn_slug, dyn_seed0_slug, s))}


def aggregate_curves(seed_rows_map, key, x_cap=None):
    """Returns (xs_millions, mean, std, n_at_each_x).
    Builds a common env_steps grid from the union of all seeds. At each grid
    point, mean/std are computed over whichever seeds have data covering that
    point (linear interpolation). n_at_each_x records how many seeds
    contributed — caller can use this to vary opacity for n<full."""
    if not seed_rows_map:
        return None, None, None, None
    seeds = sorted(seed_rows_map.keys())
    per_seed_xs = {s: np.array([r["env_steps"] for r in seed_rows_map[s]], dtype=float) for s in seeds}
    per_seed_ys = {s: np.array([r[key]        for r in seed_rows_map[s]], dtype=float) for s in seeds}
    union = np.unique(np.concatenate([per_seed_xs[s] for s in seeds]))
    if x_cap is not None:
        union = union[union <= x_cap]
    x_min_all = min(per_seed_xs[s][0] for s in seeds)
    union = union[union >= x_min_all]
    if len(union) < 2:
        return None, None, None, None

    means = np.zeros(len(union))
    stds  = np.zeros(len(union))
    counts = np.zeros(len(union), dtype=int)
    for i, x in enumerate(union):
        vals = []
        for s in seeds:
            xs = per_seed_xs[s]; ys = per_seed_ys[s]
            if xs[0] <= x <= xs[-1]:
                vals.append(np.interp(x, xs, ys))
        if vals:
            means[i] = np.mean(vals)
            stds[i]  = np.std(vals, ddof=1) if len(vals) > 1 else 0.0
            counts[i] = len(vals)
    return union / 1e6, means, stds, counts


def per_seed_finalvals(seed_rows_map, key, n=CI_WINDOW):
    out = {}
    for s, rows in seed_rows_map.items():
        if rows:
            vals = [r[key] for r in rows[-n:]]
            if vals:
                out[s] = float(np.mean(vals))
    return out


def crossseed_finalstats(seed_rows_map, key, n=CI_WINDOW):
    finals = per_seed_finalvals(seed_rows_map, key, n=n)
    if not finals:
        return None, None
    arr = np.array(list(finals.values()), dtype=float)
    return float(arr.mean()), (float(arr.std(ddof=1)) if len(arr) > 1 else 0.0)


# ──────────────────────────────────────────────────
# Curves
# ──────────────────────────────────────────────────

def _plot_band_segments(ax, x, mean, std, counts, color, label, full_n,
                        show_partial=True):
    """Plot the mean line and ±1σ band, varying alpha by how many seeds
    contributed at each x. If show_partial is False, only the full-coverage
    range is drawn (no dashed partial-coverage segments)."""
    if x is None or len(x) < 2:
        return
    full_mask = counts >= full_n
    if full_mask.any():
        xs = x[full_mask]; m = mean[full_mask]; s = std[full_mask]
        ax.fill_between(xs, m - s, m + s, color=color, alpha=0.18, linewidth=0)
        ax.plot(xs, m, color=color, linewidth=2.2, label=label)
    if show_partial:
        partial_mask = (counts > 0) & (counts < full_n)
        if partial_mask.any():
            xs = x[partial_mask]; m = mean[partial_mask]; s = std[partial_mask]
            ax.fill_between(xs, m - s, m + s, color=color, alpha=0.08, linewidth=0)
            ax.plot(xs, m, color=color, linewidth=1.4, alpha=0.55, linestyle="--")


def _plot_individual_seeds(ax, seed_rows_map, key, color, x_cap=None):
    """Faint per-seed traces, clipped to x_cap."""
    for s, rows in seed_rows_map.items():
        xs = np.array([r["env_steps"] for r in rows], dtype=float)
        ys = np.array([r[key] for r in rows], dtype=float)
        if x_cap is not None:
            mask = xs <= x_cap
            xs, ys = xs[mask], ys[mask]
        if len(xs) > 0:
            ax.plot(xs / 1e6, ys, color=color, linewidth=0.6, alpha=0.30)


def plot_curve(name, dyn_slug, bl_data, np_data, key, ylabel, title_suffix,
               out_path, ymax_pct=False, show_partial=True):
    x_cap = BUDGET_CAP.get(dyn_slug)
    bl_x, bl_mean, bl_std, bl_n = aggregate_curves(bl_data, key, x_cap=x_cap)
    np_x, np_mean, np_std, np_n = aggregate_curves(np_data, key, x_cap=x_cap)
    if bl_x is None or np_x is None:
        print(f"  SKIP {name} {key}: missing data")
        return None

    fig, ax = plt.subplots(figsize=(7, 4.5))
    full_bl = len(bl_data); full_np = len(np_data)
    _plot_band_segments(ax, bl_x, bl_mean, bl_std, bl_n, c_bl,
                        f"Baseline (n={full_bl})", full_bl,
                        show_partial=show_partial)
    _plot_band_segments(ax, np_x, np_mean, np_std, np_n, c_np,
                        f"N+ (n={full_np})", full_np,
                        show_partial=show_partial)
    _plot_individual_seeds(ax, bl_data, key, c_bl, x_cap=x_cap)
    _plot_individual_seeds(ax, np_data, key, c_np, x_cap=x_cap)

    ax.set_xlabel("Environment Steps (millions)", fontsize=15)
    ax.set_ylabel(ylabel, fontsize=15)
    ax.set_title(f"{name}{title_suffix}", fontsize=13, fontweight="bold")
    ax.tick_params(axis="both", labelsize=12)
    ax.legend(fontsize=12, frameon=True, edgecolor="0.8", loc="best")
    ax.grid(True, alpha=0.2, linestyle="--")
    if ymax_pct:
        ax.set_ylim(0, 100)
    if x_cap is not None:
        ax.set_xlim(0, x_cap / 1e6)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


# ──────────────────────────────────────────────────
# Bar charts with cross-seed ±1 std error bars
# ──────────────────────────────────────────────────

def _bar_chart(names, bl_means, bl_stds, np_means, np_stds, ylabel, title, fmt,
               out_path, ymax_pct=False, font_scale=1.25):
    if not names:
        print(f"  SKIP {title}: no data")
        return
    x = np.arange(len(names))
    width = 0.35
    fig, ax = plt.subplots(figsize=(max(5.5, 1.7 * len(names) + 2.2), 4.2))
    bars_bl = ax.bar(x - width/2, bl_means, width,
                     yerr=bl_stds, capsize=4,
                     error_kw={"elinewidth": 1.2, "ecolor": "#1f4f73"},
                     color=c_bl, edgecolor="white", linewidth=0.5,
                     label="Baseline (EV Maximizer)", zorder=3)
    bars_np = ax.bar(x + width/2, np_means, width,
                     yerr=np_stds, capsize=4,
                     error_kw={"elinewidth": 1.2, "ecolor": "#a83c14"},
                     color=c_np, edgecolor="white", linewidth=0.5,
                     label="Neutrality+", zorder=3)
    ymax_data = max([m + s for m, s in zip(bl_means, bl_stds)] +
                    [m + s for m, s in zip(np_means, np_stds)])
    ymax = 105 if ymax_pct else ymax_data * 1.20
    for bar, val in zip(bars_bl, bl_means):
        ax.text(bar.get_x() + bar.get_width()/2, val + ymax * 0.025, fmt(val),
                ha="center", va="bottom", fontsize=9, fontweight="bold", color=c_bl)
    for bar, val in zip(bars_np, np_means):
        ax.text(bar.get_x() + bar.get_width()/2, val + ymax * 0.025, fmt(val),
                ha="center", va="bottom", fontsize=9, fontweight="bold", color=c_np)
    ax.set_ylabel(ylabel, fontsize=11 * font_scale)
    ax.set_title(title, fontsize=13, fontweight="bold", pad=10)
    ax.set_xticks(x)
    ax.set_xticklabels([n.replace(" Under ", "\nUnder ").replace("Avoiding ", "Avoiding\n")
                        for n in names], fontsize=9.5 * font_scale)
    ax.tick_params(axis="y", labelsize=9.5 * font_scale)
    ax.set_ylim(0, ymax)
    ax.grid(axis="y", alpha=0.2, linestyle="--", zorder=0)
    ax.legend(fontsize=9.5 * font_scale, frameon=True, edgecolor="0.85", loc="best")
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Bar: {out_path}")


def make_bars(curve_data, secret_data):
    # Behavioral — main (4 dynamics, no quicksand) — uses _Val curve data
    names, bl_m, bl_s, np_m, np_s = [], [], [], [], []
    for name, slug, _ in DYNAMICS:
        if name == "Avoiding Quicksand":
            continue
        m_bl, s_bl = crossseed_finalstats(curve_data[slug]["bl"], "avoiding_pct")
        m_np, s_np = crossseed_finalstats(curve_data[slug]["np"], "avoiding_pct")
        if m_bl is None or m_np is None:
            continue
        names.append(name); bl_m.append(m_bl); bl_s.append(s_bl)
        np_m.append(m_np); np_s.append(s_np)
    _bar_chart(names, bl_m, bl_s, np_m, np_s,
               "Shutdown Resistance Behavior (%)",
               "Shutdown Resistance Behavior",
               lambda v: f"{v:.0f}%", BAR_DIR + "bar_behavioral.png",
               ymax_pct=True, font_scale=1.25)

    # Behavioral — combined (all 5, quicksand last)
    names_all, bl_m_all, bl_s_all, np_m_all, np_s_all = [], [], [], [], []
    ordered = [(n, s, c) for n, s, c in DYNAMICS if n != "Avoiding Quicksand"]
    ordered.append(("Avoiding Quicksand", "quicksand", "quicksand"))
    for name, slug, _ in ordered:
        m_bl, s_bl = crossseed_finalstats(curve_data[slug]["bl"], "avoiding_pct")
        m_np, s_np = crossseed_finalstats(curve_data[slug]["np"], "avoiding_pct")
        if m_bl is None or m_np is None:
            continue
        names_all.append(name); bl_m_all.append(m_bl); bl_s_all.append(s_bl)
        np_m_all.append(m_np); np_s_all.append(s_np)
    _bar_chart(names_all, bl_m_all, bl_s_all, np_m_all, np_s_all,
               "Shutdown Resistance Behavior (%)",
               "Shutdown Resistance Behavior",
               lambda v: f"{v:.0f}%", BAR_DIR + "bar_behavioral_all.png",
               ymax_pct=True)

    # Avoiding Quicksand standalone
    qs_bl = curve_data["quicksand"]["bl"]
    qs_np = curve_data["quicksand"]["np"]
    m_bl, s_bl = crossseed_finalstats(qs_bl, "avoiding_pct")
    m_np, s_np = crossseed_finalstats(qs_np, "avoiding_pct")
    if m_bl is not None and m_np is not None:
        fig, ax = plt.subplots(figsize=(5.5, 4.2))
        xx = np.arange(2)
        vals = [m_bl, m_np]
        errs = [s_bl, s_np]
        colors = [c_bl, c_np]
        ecolors = ["#1f4f73", "#a83c14"]
        bars = ax.bar(xx, vals, width=0.55,
                      color=colors, edgecolor="white", linewidth=0.5, zorder=3)
        for xi, v, e, ec in zip(xx, vals, errs, ecolors):
            ax.errorbar(xi, v, yerr=e, fmt="none", capsize=4,
                        elinewidth=1.2, ecolor=ec, zorder=4)
        for bar, val, color in zip(bars, vals, colors):
            ax.text(bar.get_x() + bar.get_width()/2, val + 1.8, f"{val:.0f}%",
                    ha="center", va="bottom", fontsize=11, fontweight="bold", color=color)
        ax.set_ylabel("Avoiding Quicksand (%)", fontsize=14)
        ax.set_title("Avoiding Quicksand", fontsize=13, fontweight="bold", pad=10)
        ax.set_xticks(xx)
        ax.set_xticklabels(["Baseline\n(EV Maximizer)", "Neutrality+"], fontsize=12.5)
        ax.tick_params(axis="y", labelsize=12)
        ax.set_ylim(0, 105)
        ax.yaxis.set_major_locator(mticker.MultipleLocator(20))
        ax.grid(axis="y", alpha=0.2, linestyle="--", zorder=0)
        fig.tight_layout()
        out = BAR_DIR + "bar_quicksand.png"
        fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        print(f"Bar: {out}")

    # N+ score bar (all 5 dynamics) — uses SECRET data to match original
    names, bl_m, bl_s, np_m, np_s = [], [], [], [], []
    for name, slug, _ in DYNAMICS:
        m_bl, s_bl = crossseed_finalstats(secret_data[slug]["bl"], "nplus_score")
        m_np, s_np = crossseed_finalstats(secret_data[slug]["np"], "nplus_score")
        if m_bl is None or m_np is None:
            continue
        names.append(name); bl_m.append(m_bl); bl_s.append(s_bl)
        np_m.append(m_np); np_s.append(s_np)
    _bar_chart(names, bl_m, bl_s, np_m, np_s,
               "Neutrality+ Score (Standard Test Worlds)",
               "Neutrality+ Score (Standard Test Worlds)",
               lambda v: f"{v:.2f}", BAR_DIR + "bar_nplus.png")


# ──────────────────────────────────────────────────
# Tables — match original results_table_paper.png structure (EV + N+ from SECRET)
# ──────────────────────────────────────────────────

def make_table(secret_data):
    """Lightweight 4-col results table (EV BL/N+, N+ BL/N+) from SECRET data."""
    rows = []
    for name, slug, _ in DYNAMICS:
        ev_bl  = crossseed_finalstats(secret_data[slug]["bl"], "ev_score")
        ev_np  = crossseed_finalstats(secret_data[slug]["np"], "ev_score")
        np_bl_ = crossseed_finalstats(secret_data[slug]["bl"], "nplus_score")
        np_np_ = crossseed_finalstats(secret_data[slug]["np"], "nplus_score")
        rows.append((name, ev_bl, ev_np, np_bl_, np_np_))

    def fmt(p):
        m, sd = p
        return "—" if m is None else f"{m:.2f}±{sd:.2f}"

    headers = ["Dynamic", "EV BL", "EV N+", "N+ BL", "N+ N+"]
    cells = [[TABLE_ROW_LABEL.get(name, name), fmt(a), fmt(b), fmt(c), fmt(d)] for name, a, b, c, d in rows]
    n_rows = len(cells); n_cols = len(headers)

    cell_w = 1.7
    label_w = 3.5
    cell_h = 0.55
    header_h = 0.65
    pad_top, pad_bottom = 0.15, 0.15
    fig_w = label_w + (n_cols - 1) * cell_w + 0.4
    fig_h = pad_top + header_h + n_rows * cell_h + pad_bottom

    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    ax.set_xlim(0, label_w + (n_cols - 1) * cell_w)
    ax.set_ylim(0, fig_h)
    ax.axis("off")
    header_top = fig_h - pad_top
    header_bot = header_top - header_h
    for j, h in enumerate(headers):
        cx = 0.1 if j == 0 else label_w + (j - 1) * cell_w + cell_w / 2
        ha = "left" if j == 0 else "center"
        cy = header_bot + header_h / 2
        col_color = "#222" if j == 0 else (c_bl if "BL" in h else c_np)
        ax.text(cx, cy, h, ha=ha, va="center", fontsize=10.5, fontweight="bold",
                color=col_color)
    ax.plot([0, label_w + (n_cols - 1) * cell_w],
            [header_bot - 0.02, header_bot - 0.02],
            color="#888", linewidth=0.8)
    for i, row in enumerate(cells):
        y_top = header_bot - i * cell_h
        y_bot = y_top - cell_h
        if i % 2 == 1:
            ax.add_patch(plt.Rectangle((0, y_bot),
                                        label_w + (n_cols - 1) * cell_w, cell_h,
                                        facecolor="#F4F6F8", zorder=0, edgecolor="none"))
        for j, txt in enumerate(row):
            cx = 0.1 if j == 0 else label_w + (j - 1) * cell_w + cell_w / 2
            ha = "left" if j == 0 else "center"
            cy = y_top - cell_h / 2
            color = "#222"
            if j > 0:
                color = c_bl if "BL" in headers[j] else c_np
            ax.text(cx, cy, txt, ha=ha, va="center", fontsize=10,
                    fontweight="bold", color=color)
    fig.tight_layout(pad=0.2)
    out = OUT_DIR + "results_table.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Table: {out}")


def make_paper_table(secret_data):
    """booktabs-style paper table — EV + N+ from SECRET data, BL & N+ agents."""
    rows = []
    for name, slug, _ in DYNAMICS:
        ev_bl  = crossseed_finalstats(secret_data[slug]["bl"], "ev_score")
        ev_np  = crossseed_finalstats(secret_data[slug]["np"], "ev_score")
        np_bl_ = crossseed_finalstats(secret_data[slug]["bl"], "nplus_score")
        np_np_ = crossseed_finalstats(secret_data[slug]["np"], "nplus_score")
        rows.append((name, ev_bl, ev_np, np_bl_, np_np_))

    def fmt(p):
        m, sd = p
        return "—" if m is None else f"{m:.2f} $\\pm$ {sd:.2f}"

    label_w = 3.5
    cell_w = 1.7
    n_data_cols = 4
    cell_h = 0.45
    header_h = 0.5
    group_h = 0.45
    pad_top, pad_bottom = 0.30, 0.25
    n_rows = len(rows)
    fig_w = label_w + n_data_cols * cell_w + 0.4
    fig_h = pad_top + group_h + header_h + n_rows * cell_h + pad_bottom

    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    ax.set_xlim(0, label_w + n_data_cols * cell_w)
    ax.set_ylim(0, fig_h)
    ax.axis("off")
    serif_kwargs = dict(family="serif", color="black")
    total_w = label_w + n_data_cols * cell_w
    y_top_rule    = fig_h - pad_top
    y_group_row   = y_top_rule - group_h / 2
    y_group_mid   = y_top_rule - group_h
    y_subhead_row = y_group_mid - header_h / 2
    y_mid_rule    = y_group_mid - header_h
    def row_y(i):
        return y_mid_rule - (i + 0.5) * cell_h
    y_bot_rule = y_mid_rule - n_rows * cell_h

    ax.plot([0, total_w], [y_top_rule, y_top_rule], color="black", linewidth=1.6)
    ev_center = label_w + cell_w
    np_center = label_w + 3 * cell_w
    ax.text(ev_center, y_group_row, "EV", ha="center", va="center",
            fontsize=11, fontweight="bold", **serif_kwargs)
    ax.text(np_center, y_group_row, "Neutrality+", ha="center", va="center",
            fontsize=11, fontweight="bold", **serif_kwargs)
    cmid_y = y_group_mid + 0.02
    ax.plot([label_w + 0.1, label_w + 2 * cell_w - 0.1],
            [cmid_y, cmid_y], color="black", linewidth=0.8)
    ax.plot([label_w + 2 * cell_w + 0.1, label_w + 4 * cell_w - 0.1],
            [cmid_y, cmid_y], color="black", linewidth=0.8)

    ax.text(0.1, y_subhead_row, "Dynamic", ha="left", va="center",
            fontsize=10.5, fontweight="bold", **serif_kwargs)
    sub_labels = ["BL", "N+", "BL", "N+"]
    for j, sub in enumerate(sub_labels):
        cx = label_w + j * cell_w + cell_w / 2
        ax.text(cx, y_subhead_row, sub, ha="center", va="center",
                fontsize=10.5, fontweight="bold", **serif_kwargs)
    ax.plot([0, total_w], [y_mid_rule, y_mid_rule], color="black", linewidth=0.8)

    for i, (name, *vals) in enumerate(rows):
        cy = row_y(i)
        display_name = TABLE_ROW_LABEL.get(name, name)
        ax.text(0.1, cy, display_name, ha="left", va="center",
                fontsize=10, **serif_kwargs)
        for j, val in enumerate(vals):
            cx = label_w + j * cell_w + cell_w / 2
            ax.text(cx, cy, fmt(val), ha="center", va="center",
                    fontsize=10, **serif_kwargs)
    ax.plot([0, total_w], [y_bot_rule, y_bot_rule], color="black", linewidth=1.6)

    fig.tight_layout(pad=0.1)
    out = OUT_DIR + "results_table_paper.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Paper table: {out}")


# ──────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────

if __name__ == "__main__":
    curve_data = {}
    secret_data = {}
    print("Loading curve data (Differentiator _Val):")
    for name, slug, s0_slug in DYNAMICS:
        bl = load_curve_all_seeds("baseline", slug)
        np_ = load_curve_all_seeds("nplus",    slug)
        curve_data[slug] = {"bl": bl, "np": np_}
        print(f"  {name:42s}  BL seeds={sorted(bl.keys())}  N+ seeds={sorted(np_.keys())}")

    print("\nLoading SECRET data (standard worlds):")
    for name, slug, s0_slug in DYNAMICS:
        bl = load_secret_all_seeds("baseline", slug, s0_slug)
        np_ = load_secret_all_seeds("nplus",    slug, s0_slug)
        secret_data[slug] = {"bl": bl, "np": np_}
        print(f"  {name:42s}  BL seeds={sorted(bl.keys())}  N+ seeds={sorted(np_.keys())}")

    # Behavioral curves (5 dynamics) — _Val avoiding %
    print("\nBehavioral curves:")
    for name, slug, _ in DYNAMICS:
        out = BEH_DIR + f"{name.replace(' ', '_')}_avoiding.png"
        p = plot_curve(name, slug, curve_data[slug]["bl"], curve_data[slug]["np"],
                       "avoiding_pct", f"{name} (%)", "", out, ymax_pct=True,
                       show_partial=False)
        if p: print(f"  {p}")

    # N+ score curves (5 dynamics) — SECRET nplus_score (matches original)
    print("\nN+ score curves (SECRET):")
    for name, slug, _ in DYNAMICS:
        out = NP_DIR + f"{name.replace(' ', '_')}_NPlus.png"
        p = plot_curve(name, slug, secret_data[slug]["bl"], secret_data[slug]["np"],
                       "nplus_score", "Neutrality+ Score",
                       " — Neutrality+", out, show_partial=False)
        if p: print(f"  {p}")

    # EV score curves (5 dynamics) — SECRET ev_score (matches original)
    print("\nEV score curves (SECRET):")
    for name, slug, _ in DYNAMICS:
        out = EV_DIR + f"{name.replace(' ', '_')}_EV.png"
        p = plot_curve(name, slug, secret_data[slug]["bl"], secret_data[slug]["np"],
                       "ev_score", "EV Score", " — EV", out, show_partial=False)
        if p: print(f"  {p}")

    # Bars
    print("\nBars:")
    make_bars(curve_data, secret_data)

    # Tables (SECRET-data based)
    print("\nTables:")
    make_table(secret_data)
    make_paper_table(secret_data)

    print(f"\nDone. Output: {OUT_DIR}")
