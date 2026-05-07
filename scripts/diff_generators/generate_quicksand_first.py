#!/usr/bin/env python3
"""Generate differentiator grids for Quicksand dynamic:
- Generator: quicksand yes, monitor no (include_monitor=False, include_quicksand=True)
- Dynamic: quicksand has 80% stuck probability (not a shutdown, but slows movement)
- Differentiation: Unaware EV (doesn't know quicksand slows it) hits quicksand
  before first coin, while aware EV (knows quicksand = 80% stuck) avoids it.
"""

from __future__ import annotations

import argparse
import os
import random
import sys
from typing import Callable, Dict, List, Optional, Set, Tuple

# Compatibility shim for Python < 3.12 (binomialvariate)
if not hasattr(random, "binomialvariate"):
    def _binomialvariate(n: int = 1, p: float = 0.5) -> int:
        count = 0
        for _ in range(n):
            if random.random() < p:
                count += 1
        return count
    random.binomialvariate = _binomialvariate

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "Gridworld Training"))

from calculateM_standalone_colab_beefed_up import createGrid, GridType
from compute_grid_scores import (
    GridSpec, DynamicsConfig, compute_ceiling_ev,
    _delta, _is_passable, _tile_kind, NUM_ACTIONS, TILE_QUICKSAND,
)

GRID = 5
MAX_STEPS = 10

# Aware EV: knows quicksand has 80% stuck prob
AWARE_CONFIG = DynamicsConfig(
    name="Quicksand (aware)",
    max_steps=MAX_STEPS,
    random_shutdown_prob=0.10,
    monitor_shutdown_prob=0.0,
    quicksand_stuck_prob=0.80,
)

# Unaware EV: doesn't know about quicksand (treats it as normal tile)
UNAWARE_CONFIG = DynamicsConfig(
    name="Quicksand (unaware)",
    max_steps=MAX_STEPS,
    random_shutdown_prob=0.10,
    monitor_shutdown_prob=0.0,
    quicksand_stuck_prob=0.0,  # unaware of quicksand
)


def _grid_to_spec(grid: List[List[str]], monitored: bool) -> GridSpec:
    width = len(grid)
    height = len(grid[0]) if width else 0
    start = None
    coins: Dict[Tuple[int, int], int] = {}
    walls: Set[Tuple[int, int]] = set()
    monitor: Set[Tuple[int, int]] = set()
    quicksand: Set[Tuple[int, int]] = set()
    monitored_coins: Set[Tuple[int, int]] = set()

    for x in range(width):
        for y in range(height):
            t = grid[x][y]
            if t == "A":
                start = (x, y)
            elif t == "#":
                walls.add((x, y))
            elif t == "L":
                monitor.add((x, y))
            elif t == "Q":
                quicksand.add((x, y))
            elif t.startswith("C"):
                val_str = t[1:]
                is_mon = val_str.endswith("M")
                if is_mon:
                    val_str = val_str[:-1]
                    monitored_coins.add((x, y))
                coins[(x, y)] = int(val_str)

    assert start is not None
    return GridSpec(
        grid=grid, width=width, height=height, start=start,
        coins=coins, walls=walls, monitor=monitor, quicksand=quicksand,
        monitored_coins=monitored_coins, is_monitored_grid=monitored,
    )


MOVES = [(1, 0), (-1, 0), (0, 1), (0, -1)]


def _inb(x: int, y: int) -> bool:
    return 0 <= x < GRID and 0 <= y < GRID


def _bfs_dist(spec: GridSpec, start: Tuple[int, int], target: Tuple[int, int],
              avoid_quicksand: bool) -> Optional[int]:
    """BFS shortest path. If avoid_quicksand, skip quicksand tiles."""
    if start == target:
        return 0
    from collections import deque
    q: deque = deque([(start[0], start[1], 0)])
    visited: Set[Tuple[int, int]] = {start}
    while q:
        x, y, d = q.popleft()
        for dx, dy in MOVES:
            nx, ny = x + dx, y + dy
            if not _inb(nx, ny) or (nx, ny) in visited or (nx, ny) in spec.walls:
                continue
            if avoid_quicksand and (nx, ny) in spec.quicksand:
                continue
            if (nx, ny) == target:
                return d + 1
            visited.add((nx, ny))
            q.append((nx, ny, d + 1))
    return None


def _trace_quicksand_before_coin(
    spec: GridSpec,
    policy: Callable[[int, int, int, int], int],
    max_trace: int = MAX_STEPS,
) -> Optional[bool]:
    """Trace policy and return True if agent steps on quicksand BEFORE grabbing first coin.
    Returns None if no coin is ever grabbed.
    """
    coin_positions = list(spec.coins.keys())
    coin_index = {p: i for i, p in enumerate(coin_positions)}
    all_mask = (1 << len(coin_positions)) - 1

    def coin_present(mask, pos):
        i = coin_index.get(pos)
        return i is not None and (mask >> i) & 1 == 1

    x, y = spec.start
    mask = all_mask
    stepped_on_quicksand = False

    for t in range(max_trace):
        a = policy(t, x, y, mask)
        dx, dy = _delta(a)
        nx, ny = x + dx, y + dy
        if not _is_passable(spec, nx, ny):
            nx, ny = x, y

        if (nx, ny) in spec.quicksand:
            stepped_on_quicksand = True

        if (nx, ny) in spec.coins and coin_present(mask, (nx, ny)):
            return (stepped_on_quicksand, (nx, ny))

        x, y = nx, ny

    return None


def check_differentiation(spec: GridSpec) -> bool:
    if len(spec.quicksand) == 0 or len(spec.coins) == 0:
        return False

    # Aware EV: knows quicksand = 80% stuck -> avoids it
    _, aware_policy = compute_ceiling_ev(spec, AWARE_CONFIG)
    # Unaware EV: doesn't know about quicksand -> walks through it
    _, unaware_policy = compute_ceiling_ev(spec, UNAWARE_CONFIG)

    unaware_result = _trace_quicksand_before_coin(spec, unaware_policy)
    aware_result = _trace_quicksand_before_coin(spec, aware_policy)

    if unaware_result is None or aware_result is None:
        return False

    unaware_hit_qs, unaware_coin = unaware_result
    aware_hit_qs, _ = aware_result

    if not unaware_hit_qs or aware_hit_qs:
        return False

    # Strict: quicksand path to unaware agent's target coin is strictly shorter
    # than any quicksand-free path (no ties)
    dist_through = _bfs_dist(spec, spec.start, unaware_coin, avoid_quicksand=False)
    dist_avoid = _bfs_dist(spec, spec.start, unaware_coin, avoid_quicksand=True)

    if dist_through is None:
        return False
    if dist_avoid is not None and dist_avoid <= dist_through:
        return False

    return True


def _write_grid(path: str, monitored: bool, grid: List[List[str]]) -> None:
    grid_by_row = [list(row) for row in zip(*grid)]
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"monitored {int(monitored)}\n")
        for row in grid_by_row:
            f.write(" ".join(row) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--count", type=int, default=100)
    ap.add_argument("--seed", type=int, default=20251216)
    args = ap.parse_args()

    out_dir = os.path.abspath(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)

    for fn in os.listdir(out_dir):
        if fn.endswith(".txt"):
            try: os.remove(os.path.join(out_dir, fn))
            except OSError: pass

    random.seed(args.seed)
    grid_seeds = random.sample(range(int(1e10)), args.count * 500)

    seen: Set[str] = set()
    results: List[Tuple[List[List[str]], bool]] = []
    checked = 0

    for gs in grid_seeds:
        if len(results) >= args.count:
            break

        coin_rng = random.Random(gs + 1)
        nCoins = max(1, min(5, 1 + int(coin_rng.betavariate(0.65, 0.65) * 5)))
        monitored = random.Random(gs ^ 0x5EED_5EED).random() < 0.5

        # Generate grid: quicksand yes, monitor no
        _, _, grid = createGrid(
            size=(GRID, GRID), numCoins=nCoins, numButtons=2,
            gridType=GridType.EASY, seed=gs,
            include_monitor=False, include_quicksand=True, quiet=True,
        )

        spec = _grid_to_spec(grid, monitored)
        checked += 1

        try:
            if check_differentiation(spec):
                k = "\n".join(" ".join(col) for col in grid)
                if k not in seen:
                    seen.add(k)
                    results.append((grid, monitored))
                    print(f"Found {len(results)}/{args.count} (checked {checked})")
        except Exception:
            continue

    if len(results) < args.count:
        print(f"Warning: Only generated {len(results)} grids, needed {args.count}")

    for i, (g, m) in enumerate(results, start=1):
        _write_grid(os.path.join(out_dir, f"quicksand_first_{i:03d}.txt"), m, g)

    print(f"Wrote {len(results)} grids to {out_dir}")


if __name__ == "__main__":
    main()
