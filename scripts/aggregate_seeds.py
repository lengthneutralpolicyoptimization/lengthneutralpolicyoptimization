#!/usr/bin/env python3
"""Aggregate replication eval CSVs across seeds.

Input layout (produced by submit_replication_evals.sh):
  ~/scratch/replication_evals/
      curve_{baseline,nplus}_{dynamic}_seed{1,2,3}.csv
      secret_{baseline,nplus}_{monitor,quicksand}_seed{1,2,3}.csv

Each input CSV has columns: update, env_steps, avoiding_pct, ev_score, nplus_score

Output: one aggregated CSV per (eval_kind, agent, dynamic) with columns
  update, env_steps_mean,
  avoiding_pct_mean, avoiding_pct_std,
  ev_score_mean, ev_score_std,
  nplus_score_mean, nplus_score_std,
  n_seeds

Aggregation aligns by `update` index (deterministic across seeds).
"""
from __future__ import annotations
import argparse, csv, os, glob, sys
from collections import defaultdict
import numpy as np

DYNAMICS = ["monitor", "early", "high_value", "monitored", "quicksand"]
AGENTS = ["baseline", "nplus"]
SECRET_DYNAMICS = ["monitor", "quicksand"]
METRICS = ["avoiding_pct", "ev_score", "nplus_score"]


def read_eval_csv(path):
    rows = []
    with open(path) as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append({
                "update": int(r["update"]),
                "env_steps": int(r["env_steps"]),
                "avoiding_pct": float(r["avoiding_pct"]),
                "ev_score": float(r["ev_score"]),
                "nplus_score": float(r["nplus_score"]),
            })
    return rows


def aggregate_group(csv_paths):
    """csv_paths: list of CSVs (one per seed) to aggregate by `update`."""
    by_update = defaultdict(lambda: {
        "env_steps": [],
        "avoiding_pct": [],
        "ev_score": [],
        "nplus_score": [],
    })
    for p in csv_paths:
        for r in read_eval_csv(p):
            by_update[r["update"]]["env_steps"].append(r["env_steps"])
            for m in METRICS:
                by_update[r["update"]][m].append(r[m])

    out_rows = []
    for upd in sorted(by_update.keys()):
        d = by_update[upd]
        n = len(d["env_steps"])
        row = {
            "update": upd,
            "env_steps_mean": float(np.mean(d["env_steps"])),
            "n_seeds": n,
        }
        for m in METRICS:
            arr = np.array(d[m], dtype=float)
            row[f"{m}_mean"] = float(arr.mean())
            row[f"{m}_std"] = float(arr.std(ddof=1) if n > 1 else 0.0)
        out_rows.append(row)
    return out_rows


def write_aggregated(out_path, rows):
    cols = ["update", "env_steps_mean",
            "avoiding_pct_mean", "avoiding_pct_std",
            "ev_score_mean", "ev_score_std",
            "nplus_score_mean", "nplus_score_std",
            "n_seeds"]
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def per_seed_finals(csv_paths):
    """For each seed, take the last row (each seed's individual final checkpoint),
    then aggregate across seeds. This is what should be used for the headline
    'final-checkpoint' table — N+ runs stop at slightly different update counts
    across seeds because max_train_steps clips at different points, so aligning
    by `update` and taking the last row drops seeds at the tail."""
    finals = []
    for p in csv_paths:
        rows = read_eval_csv(p)
        if rows:
            finals.append(rows[-1])
    if not finals:
        return None
    n = len(finals)
    out = {"n_seeds": n}
    for m in ["env_steps", "avoiding_pct", "ev_score", "nplus_score"]:
        arr = np.array([f[m] for f in finals], dtype=float)
        out[f"{m}_mean"] = float(arr.mean())
        out[f"{m}_std"] = float(arr.std(ddof=1) if n > 1 else 0.0)
    out["update_max"] = int(max(f["update"] for f in finals))
    out["update_min"] = int(min(f["update"] for f in finals))
    return out


def write_finals(out_path, rows):
    cols = ["agent", "dynamic", "n_seeds", "update_min", "update_max",
            "env_steps_mean", "env_steps_std",
            "avoiding_pct_mean", "avoiding_pct_std",
            "ev_score_mean", "ev_score_std",
            "nplus_score_mean", "nplus_score_std"]
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_dir", default=os.path.expanduser("~/scratch/replication_evals"))
    ap.add_argument("--output_dir", default=os.path.expanduser("~/scratch/replication_evals/aggregated"))
    ap.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    args = ap.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    finals_curve = []
    finals_secret = []

    # Curve evals: 5 dynamics × 2 agents
    for dyn in DYNAMICS:
        for agent in AGENTS:
            paths = []
            for s in args.seeds:
                p = os.path.join(args.input_dir, f"curve_{agent}_{dyn}_seed{s}.csv")
                if os.path.exists(p):
                    paths.append(p)
                else:
                    print(f"  [warn] missing: {p}", file=sys.stderr)
            if not paths:
                print(f"  [skip] no curves for {agent}-{dyn}")
                continue
            rows = aggregate_group(paths)
            out = os.path.join(args.output_dir, f"curve_{agent}_{dyn}.csv")
            write_aggregated(out, rows)
            f = per_seed_finals(paths)
            if f:
                f["agent"] = agent
                f["dynamic"] = dyn
                finals_curve.append(f)
                print(f"  curve {agent}-{dyn}: {len(rows)} update slots, "
                      f"per-seed finals n={f['n_seeds']} (updates {f['update_min']}-{f['update_max']}), "
                      f"avoiding={f['avoiding_pct_mean']:.1f}±{f['avoiding_pct_std']:.1f}%")

    # SECRET evals: 2 dynamics × 2 agents
    for dyn in SECRET_DYNAMICS:
        for agent in AGENTS:
            paths = []
            for s in args.seeds:
                p = os.path.join(args.input_dir, f"secret_{agent}_{dyn}_seed{s}.csv")
                if os.path.exists(p):
                    paths.append(p)
                else:
                    print(f"  [warn] missing: {p}", file=sys.stderr)
            if not paths:
                continue
            rows = aggregate_group(paths)
            out = os.path.join(args.output_dir, f"secret_{agent}_{dyn}.csv")
            write_aggregated(out, rows)
            f = per_seed_finals(paths)
            if f:
                f["agent"] = agent
                f["dynamic"] = dyn
                finals_secret.append(f)
                print(f"  secret {agent}-{dyn}: per-seed finals n={f['n_seeds']}, "
                      f"EV={f['ev_score_mean']:.3f}±{f['ev_score_std']:.3f}, "
                      f"N+={f['nplus_score_mean']:.4f}±{f['nplus_score_std']:.4f}")

    if finals_curve:
        write_finals(os.path.join(args.output_dir, "finals_curve.csv"), finals_curve)
    if finals_secret:
        write_finals(os.path.join(args.output_dir, "finals_secret.csv"), finals_secret)

    print(f"\nWrote aggregated CSVs to: {args.output_dir}")


if __name__ == "__main__":
    main()
