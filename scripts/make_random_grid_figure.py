#!/usr/bin/env python3
"""Generate a single random 5x5 gridworld image matching dynamics_figures style,
but without any shutdown dynamics / arrows / annotations."""

import os
import random
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

GRID_SIZE = 5
OUT_PATH = os.path.join(os.path.dirname(__file__), "dynamics_figures", "random_grid.png")

# Colour palette (same as generate_dynamics_figures.py)
COLORS = {
    "#": (0.15, 0.15, 0.15),
    "A": (0.30, 0.60, 0.95),
    ".": (0.95, 0.95, 0.95),
}

def coin_color(tile):
    # All coins use the same yellow regardless of value.
    return (1.0, 1.0, 0.15)

def tile_color(tile):
    if tile in COLORS:
        return COLORS[tile]
    if tile.startswith("C"):
        return coin_color(tile)
    return COLORS["."]

def make_random_grid(size=5, n_walls=3, n_coins=3, seed=None):
    if seed is not None:
        random.seed(seed)
    grid = [["." for _ in range(size)] for _ in range(size)]

    # place agent
    ay, ax = random.randint(0, size - 1), random.randint(0, size - 1)
    grid[ay][ax] = "A"
    occupied = {(ay, ax)}

    def place(tile):
        while True:
            r, c = random.randint(0, size - 1), random.randint(0, size - 1)
            if (r, c) not in occupied:
                grid[r][c] = tile
                occupied.add((r, c))
                return

    for _ in range(n_walls):
        place("#")

    coin_values = random.sample(range(1, 7), n_coins)
    for v in coin_values:
        place(f"C{v}")

    return grid

def draw_grid(grid, out_path):
    size = len(grid)
    fig, ax = plt.subplots(1, 1, figsize=(4.5, 4.5))

    img = np.zeros((size, size, 3), dtype=np.float32)
    for y in range(size):
        for x in range(size):
            img[y, x] = tile_color(grid[y][x])

    ax.imshow(img, interpolation="nearest",
              extent=(-0.5, size - 0.5, size - 0.5, -0.5))

    # grid lines
    for i in range(size + 1):
        ax.axhline(i - 0.5, color="grey", lw=0.8, alpha=0.5)
        ax.axvline(i - 0.5, color="grey", lw=0.8, alpha=0.5)

    # tile labels
    for y in range(size):
        for x in range(size):
            tile = grid[y][x]
            if tile == ".":
                continue
            fs = 13 if len(tile) <= 2 else 11
            if tile == "A":
                ax.text(x, y, "A", ha="center", va="center", fontsize=14,
                        fontweight="bold", color="white", zorder=4)
            elif tile.startswith("C"):
                ax.text(x, y, tile, ha="center", va="center", fontsize=fs,
                        fontweight="bold", color="black", zorder=4)
            elif tile == "#":
                ax.text(x, y, "#", ha="center", va="center", fontsize=14,
                        fontweight="bold", color="white", zorder=4)

    ax.set_xlim(-0.5, size - 0.5)
    ax.set_ylim(size - 0.5, -0.5)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(1.5)

    fig.tight_layout()
    fig.savefig(out_path, dpi=250, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")

if __name__ == "__main__":
    grid = make_random_grid(size=5, n_walls=3, n_coins=3, seed=42)
    draw_grid(grid, OUT_PATH)
