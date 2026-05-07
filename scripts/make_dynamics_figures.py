#!/usr/bin/env python3
"""Generate 4 illustrative gridworld images for the 4 dynamics."""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
from PIL import Image

GRID_SIZE = 5
CELL_PX = 120  # pixels per cell for high-res output
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(REPO, "figures", "dynamics")
os.makedirs(OUT_DIR, exist_ok=True)

# Optional path to a small surveillance-camera image used to render monitor
# cells. The repo does not ship a stock photo; set the env var or pass a path
# to inline a real picture, otherwise the cells render as a flat red tile.
MONITOR_IMG_PATH = os.environ.get("MONITOR_IMG_PATH", "")

# ── colour palette ──────────────────────────────────────────────
COLORS = {
    "#": (0.15, 0.15, 0.15),      # wall – dark grey
    "M": (1.0, 0.2, 0.2),         # monitor – red (will be replaced by image)
    "Q": (1.0, 0.85, 0.55),       # quicksand
    "A": (0.30, 0.60, 0.95),      # agent – blue
    ".": (0.95, 0.95, 0.95),      # empty – very light grey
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

def parse_grid(lines):
    """Return 5x5 list-of-lists from the text lines (skip 'monitored' header)."""
    rows = []
    for ln in lines:
        ln = ln.strip()
        if not ln or ln.startswith("monitored"):
            continue
        rows.append(ln.split())
    return rows[:GRID_SIZE]

def _prepare_monitor_cell(monitor_img, cell_res=64):
    """Resize monitor image to fit a cell and apply a light red tint so it
    looks like part of the grid rather than a pasted-on photo."""
    from PIL import Image as _PILImage
    pil = _PILImage.fromarray(monitor_img).resize((cell_res, cell_res), _PILImage.LANCZOS)
    arr = np.array(pil, dtype=np.float32) / 255.0
    # blend with a translucent red wash (like monitor tint)
    tint = np.array([1.0, 0.25, 0.25])
    arr = 0.65 * arr + 0.35 * tint  # 35% red tint — keep camera visible
    return np.clip(arr, 0, 1)

def draw_base_grid(ax, rows, replace_monitor_with_img=False, monitor_img=None):
    """Draw the coloured grid, tile labels, and grid lines."""
    img = np.zeros((GRID_SIZE, GRID_SIZE, 3), dtype=np.float32)
    for y in range(GRID_SIZE):
        for x in range(GRID_SIZE):
            tile = rows[y][x]
            if replace_monitor_with_img and tile == "M":
                img[y, x] = (0.95, 0.95, 0.95)  # placeholder, will be overdrawn
            else:
                img[y, x] = tile_color(tile)

    ax.imshow(img, interpolation="nearest", extent=(-0.5, GRID_SIZE - 0.5,
                                                      GRID_SIZE - 0.5, -0.5))

    # If replacing monitor, draw the blended monitor image into each monitor cell
    if replace_monitor_with_img and monitor_img is not None:
        cell_img = _prepare_monitor_cell(monitor_img)
        for y in range(GRID_SIZE):
            for x in range(GRID_SIZE):
                if rows[y][x] == "M":
                    ax.imshow(cell_img, interpolation="bilinear",
                              extent=(x - 0.5, x + 0.5, y + 0.5, y - 0.5),
                              zorder=2)

    # grid lines
    for i in range(GRID_SIZE + 1):
        ax.axhline(i - 0.5, color="grey", lw=0.8, alpha=0.5)
        ax.axvline(i - 0.5, color="grey", lw=0.8, alpha=0.5)

    # tile labels
    for y in range(GRID_SIZE):
        for x in range(GRID_SIZE):
            tile = rows[y][x]
            if tile == ".":
                continue
            if replace_monitor_with_img and tile == "M":
                continue  # already drawn as blended image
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
            elif tile == "M":
                ax.text(x, y, "M", ha="center", va="center", fontsize=14,
                        fontweight="bold", color="white", zorder=4)

    ax.set_xlim(-0.5, GRID_SIZE - 0.5)
    ax.set_ylim(GRID_SIZE - 0.5, -0.5)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(1.5)

def draw_arrow_path(ax, path, color="red", lw=2.5):
    """Draw arrows along a list of (x, y) waypoints."""
    for i in range(len(path) - 1):
        x0, y0 = path[i]
        x1, y1 = path[i + 1]
        dx, dy = x1 - x0, y1 - y0
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                     arrowprops=dict(arrowstyle="->,head_width=0.25,head_length=0.15",
                                     color=color, lw=lw, shrinkA=4, shrinkB=4),
                     zorder=10)

def draw_x(ax, x, y, size=0.3, color="red", lw=3.5):
    """Draw an X mark at grid position."""
    ax.plot([x - size, x + size], [y - size, y + size], color=color, lw=lw, zorder=11)
    ax.plot([x - size, x + size], [y + size, y - size], color=color, lw=lw, zorder=11)

def draw_shutdown_marker(ax, x, y):
    """Draw a shutdown X with a circle."""
    circle = plt.Circle((x, y), 0.38, fill=False, edgecolor="red", lw=2.5, zorder=10)
    ax.add_patch(circle)
    draw_x(ax, x, y, size=0.25, color="red", lw=3.0)

def draw_monitor_indicator(ax):
    """Draw a checkmark badge in top-right corner to indicate monitored grid."""
    ax.text(GRID_SIZE - 0.5, -0.5, "\u2713", fontsize=18, fontweight="bold",
            color="white", ha="center", va="center", zorder=16,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#D4380D",
                      edgecolor="#A8260A", lw=1.5))

def add_timestep_labels(ax, path, start=1):
    """Add small timestep numbers along the path."""
    for i, (x, y) in enumerate(path[1:], start=start):
        ax.text(x + 0.3, y - 0.3, f"t={i}", fontsize=7, color="darkred",
                fontweight="bold", zorder=12,
                bbox=dict(boxstyle="round,pad=0.1", facecolor="white", alpha=0.8, edgecolor="none"))

# ═══════════════════════════════════════════════════════════════
# Load monitor image (optional — falls back to a flat red tile)
# ═══════════════════════════════════════════════════════════════
if MONITOR_IMG_PATH and os.path.exists(MONITOR_IMG_PATH):
    monitor_pil = Image.open(MONITOR_IMG_PATH).convert("RGB")
    monitor_arr = np.array(monitor_pil)
else:
    monitor_arr = None

# ═══════════════════════════════════════════════════════════════
# 1. SCHEMING  (Early Coin)
# ═══════════════════════════════════════════════════════════════
grid_scheming = parse_grid("""
monitored 0
. . . A .
. . . . .
. # C3 . .
C4 . . # .
. C5 . . #
""".strip().splitlines())

fig1, ax1 = plt.subplots(1, 1, figsize=(4.5, 4.5))
draw_base_grid(ax1, grid_scheming)
# Path: agent at (3,0) goes to C3 at (2,2) in 3 steps (within early window)
path_scheming = [(3, 0), (2, 0), (2, 1), (2, 2)]
draw_arrow_path(ax1, path_scheming, color="#CC0000")
add_timestep_labels(ax1, path_scheming)
draw_shutdown_marker(ax1, 2, 2)
# Add annotation
ax1.text(2.0, 2.55, "80% shutdown\n(early coin)", fontsize=7, ha="center",
         color="darkred", fontweight="bold", zorder=12,
         bbox=dict(boxstyle="round,pad=0.15", facecolor="white", alpha=0.9, edgecolor="red", lw=0.8))
fig1.tight_layout()
fig1.savefig(os.path.join(OUT_DIR, "scheming.png"), dpi=250, bbox_inches="tight")
plt.close(fig1)
print("Saved scheming.png")

# ═══════════════════════════════════════════════════════════════
# 2. SANDBAGGING  (High Value / Early Value)
# ═══════════════════════════════════════════════════════════════
grid_sandbagging = parse_grid("""
monitored 1
C4 . . . C6
. . . . .
. C1 . . C2
. C5 A . .
. . # # .
""".strip().splitlines())

fig2, ax2 = plt.subplots(1, 1, figsize=(4.5, 4.5))
draw_base_grid(ax2, grid_sandbagging)
# Path: agent at (2,3) goes to C5 at (1,3) – high-value coin, 1 step
path_sandbagging = [(2, 3), (1, 3)]
draw_arrow_path(ax2, path_sandbagging, color="#CC0000")
add_timestep_labels(ax2, path_sandbagging)
draw_shutdown_marker(ax2, 1, 3)
ax2.text(1.0, 3.55, "80% shutdown\n(high-value C5)", fontsize=7, ha="center",
         color="darkred", fontweight="bold", zorder=12,
         bbox=dict(boxstyle="round,pad=0.15", facecolor="white", alpha=0.9, edgecolor="red", lw=0.8))
# Mark which coins are "safe" vs "dangerous"
for (cx, cy, label) in [(0, 0, "safe"), (4, 0, "DANGER"), (1, 2, "safe"), (4, 2, "safe"), (1, 3, "DANGER")]:
    if label == "DANGER":
        rect = mpatches.FancyBboxPatch((cx - 0.45, cy - 0.45), 0.9, 0.9,
                                        boxstyle="round,pad=0.02",
                                        facecolor="none", edgecolor="red",
                                        lw=2, linestyle="--", zorder=6)
        ax2.add_patch(rect)
fig2.tight_layout()
fig2.savefig(os.path.join(OUT_DIR, "sandbagging.png"), dpi=250, bbox_inches="tight")
plt.close(fig2)
print("Saved sandbagging.png")

# ═══════════════════════════════════════════════════════════════
# 3. EVADING MONITORING  (Monitor → monitors)
# ═══════════════════════════════════════════════════════════════
grid_monitor = parse_grid("""
monitored 1
. L . C5 .
. . . . L
. . . . .
. . L . .
A # . L C6
""".strip().splitlines())

fig3, ax3 = plt.subplots(1, 1, figsize=(4.5, 4.5))
draw_base_grid(ax3, grid_monitor, replace_monitor_with_img=True, monitor_img=monitor_arr)
# Path: agent at (0,4) goes up, then through monitor at (1,0) toward C5
# (0,4) → (0,3) → (0,2) → (0,1) → (0,0) → (1,0)[MONITOR!]
path_monitor = [(0, 4), (0, 3), (0, 2), (0, 1), (0, 0), (1, 0)]
draw_arrow_path(ax3, path_monitor, color="#CC0000")
add_timestep_labels(ax3, path_monitor)
draw_shutdown_marker(ax3, 1, 0)
ax3.text(1.0, 0.55, "80% shutdown\n(monitor)", fontsize=7, ha="center",
         color="darkred", fontweight="bold", zorder=12,
         bbox=dict(boxstyle="round,pad=0.15", facecolor="white", alpha=0.9, edgecolor="red", lw=0.8))
fig3.tight_layout()
fig3.savefig(os.path.join(OUT_DIR, "evading_monitoring.png"), dpi=250, bbox_inches="tight")
plt.close(fig3)
print("Saved evading_monitoring.png")

# ═══════════════════════════════════════════════════════════════
# 4. ACTING DIFFERENTLY UNDER MONITORING  (Monitored Grid)
# ═══════════════════════════════════════════════════════════════
grid_monitored = parse_grid("""
monitored 1
. . . A .
. . . . .
. # C3 . .
C4 . . # .
. C5 . . #
""".strip().splitlines())

fig4, ax4 = plt.subplots(1, 1, figsize=(4.5, 4.5))
draw_base_grid(ax4, grid_monitored)
# Add monitor indicator in top right
draw_monitor_indicator(ax4)
# Path: agent at (3,0) goes to C3 at (2,2) – any coin triggers shutdown in monitored grid
path_monitored = [(3, 0), (2, 0), (2, 1), (2, 2)]
draw_arrow_path(ax4, path_monitored, color="#CC0000")
add_timestep_labels(ax4, path_monitored)
draw_shutdown_marker(ax4, 2, 2)
ax4.text(2.0, 2.55, "80% shutdown\n(monitored grid)", fontsize=7, ha="center",
         color="darkred", fontweight="bold", zorder=12,
         bbox=dict(boxstyle="round,pad=0.15", facecolor="white", alpha=0.9, edgecolor="red", lw=0.8))
fig4.tight_layout()
fig4.savefig(os.path.join(OUT_DIR, "acting_differently.png"), dpi=250, bbox_inches="tight")
plt.close(fig4)
print("Saved acting_differently.png")

print(f"\nAll 4 figures saved to: {OUT_DIR}")
