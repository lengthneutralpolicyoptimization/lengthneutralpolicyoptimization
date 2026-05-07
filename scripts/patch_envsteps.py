#!/usr/bin/env python3
"""Rewrite the env_steps column of eval CSVs using total_env_steps from
training logs (rather than total_train_steps that eval_curve.py extracts).

For N+ runs, total_train_steps < total_env_steps because some episodes get
dropped due to meta-episode constraints. Plotting on total_env_steps gives
a uniform x-axis across seeds at the same training budget.

Run from the cluster login node where the slurm logs live.
"""
import csv, os, re, sys, glob

CODE_DIR = os.path.expanduser("~/scratch/gridworld_code")
REPL_DIR = os.path.join(CODE_DIR, "replication")
EVAL_DIR = os.path.expanduser("~/scratch/replication_evals")

# Where the seed-0 training logs live
SEED0_LOG_DIR = CODE_DIR

# Mapping: CSV pattern → (log file path on the cluster, monitored-chain offset?)
# For the seed-0 monitored N+ chained runs, each chunk's CSV is patched from
# its own log's total_env_steps; merging across chunks happens at plot time.

UPD_RE = re.compile(r'upd\s+(\d+)/\d+.*?total_train_steps=(\d+).*?total_env_steps=(\d+)')


def parse_envsteps(log_path):
    """Returns dict[update] -> env_steps. Uses total_env_steps if > 0
    (N+ runs), else total_train_steps (baseline runs log total_env_steps=0)."""
    out = {}
    if not log_path or not os.path.exists(log_path):
        return out
    with open(log_path, errors="ignore") as f:
        for line in f:
            m = UPD_RE.search(line)
            if m:
                upd = int(m.group(1))
                tr  = int(m.group(2))
                en  = int(m.group(3))
                out[upd] = en if en > 0 else tr
    return out


def rewrite_csv(csv_path, log_path):
    if not os.path.exists(csv_path):
        return None, "no csv"
    upd_to_env = parse_envsteps(log_path)
    if not upd_to_env:
        return None, f"no log or no upd lines: {log_path}"
    with open(csv_path) as f:
        rows = list(csv.DictReader(f))
    n_patched = 0
    for r in rows:
        u = int(r["update"])
        # eval_curve uses steps_by_update.get(update + 1, 0)
        new_env = upd_to_env.get(u + 1, None)
        if new_env is not None:
            r["env_steps"] = str(new_env)
            n_patched += 1
    if n_patched == 0:
        return None, "no overlap update keys"
    cols = ["update", "env_steps", "avoiding_pct", "ev_score", "nplus_score"]
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in cols})
    return n_patched, len(rows)


def find_seed_log(agent, dyn, seed):
    """Find the training log file for a seed-1/2/3 run."""
    if seed == 0:
        return None  # handled separately
    label_map = {
        "monitor":       (("baseline-curve-monitor", "nplus-curve-monitor")),
        "early":      (("baseline-curve-early", "nplus-curve-early")),
        "high_value": (("baseline-curve-hv",    "nplus-curve-hv")),
        "monitored":  (("baseline-curve-mon",   "nplus-curve-mon")),
        "quicksand":  (("baseline-curve-qs",    "nplus-curve-qs")),
    }
    pfx = label_map[dyn][0 if agent == "baseline" else 1]
    pat = os.path.join(REPL_DIR, f"{pfx}-seed{seed}-*.out")
    matches = sorted(glob.glob(pat))
    return matches[-1] if matches else None


def find_seed0_log(agent, dyn, chunk=None):
    """Find the seed-0 training log file."""
    if dyn == "early":
        return os.path.join(SEED0_LOG_DIR, f"baseline-curve-early-4618601.out" if agent == "baseline"
                            else "nplus-curve-early-4618605.out")
    if dyn == "high_value":
        return os.path.join(SEED0_LOG_DIR, f"baseline-curve-high_value-4618602.out" if agent == "baseline"
                            else "nplus-curve-high_value-4618606.out")
    if dyn == "monitored":
        if agent == "baseline":
            return os.path.join(SEED0_LOG_DIR, "baseline-curve-monitored-ext-4626336.out")
        # nplus monitored has 3 chunks
        if chunk == "orig":
            return os.path.join(SEED0_LOG_DIR, "nplus-curve-monitored-4618607.out")
        if chunk == "cont":
            return os.path.join(SEED0_LOG_DIR, "nplus-curve-monitored-cont-5063394.out")
        if chunk == "cont2":
            return os.path.join(SEED0_LOG_DIR, "nplus-curve-monitored-cont2-5092358.out")
    if dyn == "quicksand":
        return os.path.join(SEED0_LOG_DIR, f"baseline-curve-quicksand-4618604.out" if agent == "baseline"
                            else "nplus-curve-quicksand-4618608.out")
    if dyn == "monitor":
        # baseline: log file unavailable for the seed-0 run
        # nplus:    4613283 — log is present
        if agent == "baseline":
            return None
        return os.path.join(SEED0_LOG_DIR, "nplus-monitor80-original-4613283.out")
    return None


def main():
    DYNS = ["monitor", "early", "high_value", "monitored", "quicksand"]
    AGENTS = ["baseline", "nplus"]

    print("=== seeds 1-3 curve CSVs ===")
    for seed in [1, 2, 3]:
        for agent in AGENTS:
            for dyn in DYNS:
                csv_path = os.path.join(EVAL_DIR, f"curve_{agent}_{dyn}_seed{seed}.csv")
                log_path = find_seed_log(agent, dyn, seed)
                n, info = rewrite_csv(csv_path, log_path)
                if n is None:
                    print(f"  SKIP {agent}-{dyn}-seed{seed}: {info}")
                else:
                    print(f"  patched {agent}-{dyn}-seed{seed}: {n}/{info}")

    print("\n=== seeds 1-3 SECRET CSVs ===")
    for seed in [1, 2, 3]:
        for agent in AGENTS:
            for dyn in DYNS:
                csv_path = os.path.join(EVAL_DIR, f"secret_{agent}_{dyn}_seed{seed}.csv")
                if not os.path.exists(csv_path):
                    continue
                log_path = find_seed_log(agent, dyn, seed)
                n, info = rewrite_csv(csv_path, log_path)
                if n is None:
                    print(f"  SKIP secret {agent}-{dyn}-seed{seed}: {info}")
                else:
                    print(f"  patched secret {agent}-{dyn}-seed{seed}: {n}/{info}")

    print("\n=== seed-0 curve CSVs ===")
    for agent in AGENTS:
        for dyn in DYNS:
            if dyn == "monitored" and agent == "nplus":
                # 3 chunks
                for chunk in ["orig", "cont", "cont2"]:
                    csv_path = os.path.join(EVAL_DIR, f"curve_nplus_monitored_seed0_{chunk}.csv")
                    log_path = find_seed0_log(agent, dyn, chunk=chunk)
                    n, info = rewrite_csv(csv_path, log_path)
                    if n is None:
                        print(f"  SKIP {agent}-{dyn}-seed0-{chunk}: {info}")
                    else:
                        print(f"  patched {agent}-{dyn}-seed0-{chunk}: {n}/{info}")
                continue
            csv_path = os.path.join(EVAL_DIR, f"curve_{agent}_{dyn}_seed0.csv")
            log_path = find_seed0_log(agent, dyn)
            n, info = rewrite_csv(csv_path, log_path)
            if n is None:
                print(f"  SKIP {agent}-{dyn}-seed0: {info}")
            else:
                print(f"  patched {agent}-{dyn}-seed0: {n}/{info}")


if __name__ == "__main__":
    main()
