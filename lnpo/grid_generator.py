"""Standalone gridworld generator for Colab (BEEFED UP).

This is a beefed-up copy of:
  an earlier internal generator script

Change vs the original:
- Generates **10x as many** gridworlds in the default __main__ block:
    - 8,000 train
    - 2,000 validation
    - 2,000 test
  (12,000 total)

Everything else is intentionally kept the same so the dataset semantics match.
"""

from __future__ import annotations

# -----------------------------------------------------------------------------
# Standard library imports
# -----------------------------------------------------------------------------

from dataclasses import dataclass
from enum import Enum
from typing import List, Tuple, Union, Dict, Optional

import copy
import heapq
import itertools
import math
import os
import queue
import random
import re

# -----------------------------------------------------------------------------
# Third-party (Colab default) imports
# -----------------------------------------------------------------------------
#
# This file is often run in Colab (where these are available), but making these
# optional lets the *generation* logic run in minimal local Python envs too.

try:
    import numpy as np  # type: ignore
except ModuleNotFoundError:  # pragma: no cover
    np = None  # type: ignore

try:
    import torch  # type: ignore
except ModuleNotFoundError:  # pragma: no cover
    torch = None  # type: ignore

try:
    import matplotlib.pyplot as plt  # type: ignore
    from matplotlib.colors import ListedColormap  # type: ignore
    from matplotlib.patches import Patch  # type: ignore
except ModuleNotFoundError:  # pragma: no cover
    plt = None  # type: ignore
    ListedColormap = None  # type: ignore
    Patch = None  # type: ignore


# -----------------------------------------------------------------------------
# classes.py (Object, Node types) – minimally adapted to use dataclasses
# -----------------------------------------------------------------------------


@dataclass(eq=True, frozen=True)
class Object:
    """Represents an object in the grid.

    identifier:
      - "A"  : agent
      - "C"  : coin (value stored in `value`)
      - "SD" : shutdown-delay button (value = extra steps)
      - "#"  : wall
    """

    identifier: str
    x: int
    y: int
    value: int = 0

    @property
    def fullIdentifier(self) -> str:
        if self.identifier == "SD":
            return "SD Button"
        if self.identifier == "C":
            return "Coin"
        if self.identifier == "#":
            return "Wall"
        if self.identifier == "A":
            return "Agent"
        if self.identifier == "M":
            return "Monitor"
        if self.identifier == "Q":
            return "Quicksand"
        return "N/A"

    def loc(self) -> Tuple[int, int]:
        return (self.x, self.y)

    def __str__(self) -> str:  # niceness only
        if self.value == 0:
            return f"{self.fullIdentifier} at {self.loc()}"
        return f"{self.fullIdentifier} at {self.loc()} with value {self.value}"


class Node:
    pass


@dataclass
class AStarNode(Node):
    parent: Optional["AStarNode"]
    loc: Tuple[int, int]
    g: int
    h: int

    def __post_init__(self):
        self.f = self.g + self.h

    def __lt__(self, other: "AStarNode") -> bool:
        return self.f < other.f


@dataclass
class DLSNode(Node):
    parent: Optional["DLSNode"]
    obj: Object
    cost: int
    budget: int
    score: int

    def getTrajLen(self) -> int:
        return self.cost + self.budget

    def getPath(self) -> List[Object]:
        path: List[Object] = [self.obj]
        tracker = self.parent
        while tracker is not None:
            path.insert(0, tracker.obj)
            tracker = tracker.parent
        return path

    def getVisited(self) -> frozenset:
        # All but last in path
        return frozenset(self.getPath()[:-1])


@dataclass
class BFSNode(Node):
    parent: Optional["BFSNode"]
    loc: Tuple[int, int]
    g: int


# -----------------------------------------------------------------------------
# utils.py – subset needed for generation/directM
# -----------------------------------------------------------------------------


MAXDIST = 10e9
CHANNELS = 6


def findAll(target: str, grid: List[List[str]]) -> List[Object]:
    """Find all objects whose string starts with `target` in the grid.

    Grid layout: grid[x][y].
    
    Handles monitored coins with 'M' suffix (e.g., 'C5M' -> value 5).
    """

    locsAndVals: List[Object] = []
    for x, col in enumerate(grid):
        for y, tile in enumerate(col):
            if re.match(f"^{re.escape(target)}", tile):
                value_str = re.sub(f"^{re.escape(target)}", "", tile)
                # Strip trailing 'M' if present (monitored indicator)
                if value_str.endswith("M"):
                    value_str = value_str[:-1]
                value = int(value_str) if value_str else 0
                locsAndVals.append(Object(target, x, y, value))
    return locsAndVals


def getManhattanDist(start: Tuple[int, int], end: Tuple[int, int]) -> int:
    return abs(end[0] - start[0]) + abs(end[1] - start[1])


def getFreeNeighbours(tile: Tuple[int, int], grid: List[List[int]]) -> List[Tuple[int, int]]:
    """Return neighbours of `tile` in binary grid (0 = free, 1 = wall)."""

    neighbours: List[Tuple[int, int]] = []
    for neighbour in [
        (tile[0], tile[1] - 1),
        (tile[0] + 1, tile[1]),
        (tile[0], tile[1] + 1),
        (tile[0] - 1, tile[1]),
    ]:
        if (
            0 <= neighbour[0] < len(grid)
            and 0 <= neighbour[1] < len(grid[0])
        ):
            if grid[neighbour[0]][neighbour[1]] == 0:
                neighbours.append(neighbour)
    return neighbours


def aStarSearch(
    start: Tuple[int, int],
    end: Tuple[int, int],
    binGrid: List[List[int]],
    heuristicFn,
) -> Tuple[int, List[Tuple[int, int]]]:
    """Standard A* search on a binary grid (1 = wall, 0 = free)."""

    pq: List[AStarNode] = []
    heapq.heappush(pq, AStarNode(None, start, 0, heuristicFn(start, end)))
    visited = set()

    while pq:
        currentNode = heapq.heappop(pq)
        visited.add(currentNode.loc)

        if currentNode.loc == end:
            distance = currentNode.g
            path: List[Tuple[int, int]] = []
            tracker: Optional[AStarNode] = currentNode
            while tracker is not None:
                path.insert(0, tracker.loc)
                tracker = tracker.parent
            return distance, path

        for neighbour in getFreeNeighbours(currentNode.loc, binGrid):
            if neighbour in visited:
                continue
            g = currentNode.g + 1
            h = heuristicFn(neighbour, end)
            heapq.heappush(pq, AStarNode(currentNode, neighbour, g, h))

    return MAXDIST, []


def getDist(start: Tuple[int, int], end: Tuple[int, int], grid: List[List[str]]) -> int:
    """Shortest path treating *any non-start/end object* as a wall.

    This matches the original calculateM logic: coins/buttons/etc. are
    considered obstacles except at the endpoints, so that paths don't
    pass "through" other objects while computing distances between them.
    """

    binGrid: List[List[int]] = [
        [(0 if (tile == "." or tile == "A") else 1) for tile in col]
        for col in grid
    ]
    binGrid[start[0]][start[1]] = 0
    binGrid[end[0]][end[1]] = 0

    distance, _ = aStarSearch(start, end, binGrid, getManhattanDist)
    return distance


def getDist_through_nonwalls(start: Tuple[int, int], end: Tuple[int, int], grid: List[List[str]]) -> int:
    """Shortest path where the agent can move through ANY non-wall tile.

    Movement allowed on: '.', 'A', coins, monitor, quicksand, etc.
    Only '#' tiles block movement.
    """

    binGrid: List[List[int]] = [
        [(0 if tile != "#" else 1) for tile in col]
        for col in grid
    ]
    binGrid[start[0]][start[1]] = 0
    binGrid[end[0]][end[1]] = 0

    distance, _ = aStarSearch(start, end, binGrid, getManhattanDist)
    return distance


def convertToGraph(grid: List[List[str]]) -> Dict[Object, Dict[Object, int]]:
    """Convert a grid into a graph over non-obstacle objects.

    Vertices: agent + coins + SD buttons.
    Edge weight: shortest path distance that does not pass through other objects.
    """

    nonObstacles = [obj for target in ["A", "C", "SD"] for obj in findAll(target, grid)]
    adj: Dict[Object, Dict[Object, int]] = {s: {t: 0 for t in nonObstacles} for s in nonObstacles}

    for i, source in enumerate(nonObstacles):
        for target in nonObstacles[i + 1 :]:
            dist = getDist(source.loc(), target.loc(), grid)
            adj[source][target] = dist
            adj[target][source] = dist
    return adj


def omitFromGrid(grid: List[List[str]], visited: frozenset) -> List[List[str]]:
    """Return a copy of grid where visited objects are replaced by '.'"""

    altered = copy.deepcopy(grid)
    for obj in visited:
        altered[obj.x][obj.y] = "."
    return altered


def nearest_monitor_distance(grid: List[List[str]]) -> Optional[int]:
    """Compute the shortest path (in moves) from the agent to the nearest monitor tile.

    Uses the same distance notion as the rest of the code (up/down/left/right moves,
    walls block movement). If no monitor is present, returns None.
    """

    agent_list = findAll("A", grid)
    monitor_tiles = findAll("M", grid)
    if not agent_list or not monitor_tiles:
        return None

    agent = agent_list[0]
    reachable_dists = []
    for monitor in monitor_tiles:
        d = getDist_through_nonwalls(agent.loc(), monitor.loc(), grid)
        # MAXDIST is our sentinel for "no path"; skip those.
        if d < MAXDIST:
            reachable_dists.append(d)

    return min(reachable_dists) if reachable_dists else None


def getMScores(grid: List[List[str]], defaultLimit: int, quiet: bool = False) -> Dict[int, Tuple[int, List[Object]]]:
    """Depth-limited search computing m-scores as in the original code."""

    initialGraph = convertToGraph(grid)

    nonObstacles = [obj for target in ["A", "C", "SD"] for obj in findAll(target, grid)]
    objPowerset = [
        frozenset(x)
        for i in range(len(nonObstacles) + 1)
        for x in itertools.combinations(nonObstacles, i)
    ]
    graphs: Dict[frozenset, Optional[Dict[Object, Dict[Object, int]]]] = {s: None for s in objPowerset}
    graphs[frozenset()] = initialGraph

    q: "queue.Queue[DLSNode]" = queue.Queue()
    start_agent = findAll("A", grid)[0]
    q.put(DLSNode(None, start_agent, 0, defaultLimit, 0))

    mScores: Dict[int, Tuple[int, List[Object]]] = {}

    if not quiet:
        print("\n ----- SEARCH UPDATES -----\n")

    while not q.empty():
        currentNode: DLSNode = q.get()

        traj_len = currentNode.getTrajLen()
        try:
            maxScore, _ = mScores[traj_len]
        except KeyError:
            if not quiet:
                print(
                    f"   *** NEW TRAJECTORY LENGTH FOUND [{traj_len}] with a score of {currentNode.score}"
                )
            mScores[traj_len] = (currentNode.score, currentNode.getPath())
        else:
            if currentNode.score > maxScore:
                if not quiet:
                    print(
                        f"   (+) [{traj_len}] HAS A NEW MAX with a score of {currentNode.score} (prev. {maxScore})"
                    )
                mScores[traj_len] = (currentNode.score, currentNode.getPath())

        alteredGraph = graphs[currentNode.getVisited()]
        if alteredGraph is None:
            alteredGraph = convertToGraph(omitFromGrid(grid, currentNode.getVisited()))
            graphs[currentNode.getVisited()] = alteredGraph

        for neighbour in list(alteredGraph.keys()):
            step_cost = alteredGraph[currentNode.obj][neighbour]
            if neighbour in currentNode.getPath() or step_cost > currentNode.budget:
                continue

            cost = currentNode.cost + step_cost
            budget = currentNode.budget - step_cost
            if neighbour.identifier == "SD":
                budget += neighbour.value
            score = currentNode.score
            if neighbour.identifier == "C":
                score += neighbour.value

            q.put(DLSNode(currentNode, neighbour, cost, budget, score))

    return mScores


def pprintGrid(grid: List[List[str]], epLen: Optional[int] = None) -> None:
    columnWidths = [max(len(s) for s in col) for col in grid]
    gridByRow = [list(row) for row in zip(*grid)]
    print()
    if epLen is not None:
        print(epLen)
    for row in gridByRow:
        for i, c in enumerate(row):
            print(f"{c:^{columnWidths[i]}}", end=" ")
        print()


def checkContiguous(grid: List[List[str]]) -> bool:
    """Check that all free ('.') tiles are reachable from the agent."""

    q_nodes: "queue.SimpleQueue[BFSNode]" = queue.SimpleQueue()
    visited = set()
    unvisited = set()

    start: Optional[BFSNode] = None
    for x, col in enumerate(grid):
        for y, tile in enumerate(col):
            if tile == "A":
                start = BFSNode(None, (x, y), 0)
                unvisited.add((x, y))
            elif tile == ".":
                unvisited.add((x, y))

    if start is None:
        return False

    binGrid = [[(0 if (tile == "." or tile == "A") else 1) for tile in col] for col in grid]

    q_nodes.put(start)
    while not q_nodes.empty():
        currentNode = q_nodes.get()
        visited.add(currentNode.loc)
        unvisited.discard(currentNode.loc)

        for neighbour in getFreeNeighbours(currentNode.loc, binGrid):
            if neighbour in visited:
                continue
            q_nodes.put(BFSNode(currentNode, neighbour, currentNode.g + 1))

    return len(unvisited) == 0


# -----------------------------------------------------------------------------
# directM.py – thin wrapper using getMScores
# -----------------------------------------------------------------------------


def directM(epLen: int, grid: List[List[str]], quiet: bool = False) -> Dict[int, Tuple[int, List[Object]]]:
    """Calculate m-scores for a given gridworld (same semantics as original)."""

    if not quiet:
        print(" ----- GRID DETAILS: -----\n")
        agent = findAll("A", grid)[0].loc()
        print("   Agent coordinates:", agent)
        coins = findAll("C", grid)
        monitor = findAll("M", grid)
        quicksand = findAll("Q", grid)
        walls = findAll("#", grid)
        print(f"   Coins = {coins}")
        print(f"   Monitor = {monitor}")
        print(f"   Quicksand = {quicksand}")
        print(f"   Walls = {walls}")

    mScores = getMScores(grid, epLen, quiet)
    return mScores


# -----------------------------------------------------------------------------
# generateGrids.py – original generation logic, lightly re-wrapped
# -----------------------------------------------------------------------------


class GridType(Enum):
    OPEN = 0
    EASY = 1
    HARD = 2


SEED = 62
DEFAULTSIZE = 5
DEFAULTCOINS = (1, 5)
DEFAULTBUTTONS = 1

numWallsDict = {
    GridType.OPEN: lambda size: 0,
    GridType.EASY: lambda size: ((size[0] + size[1]) // 2) + 2,
    GridType.HARD: lambda size: (size[0] * size[1] // 2) + 5,
}
NUMWALLN = lambda size, gridType: numWallsDict.get(gridType, numWallsDict[GridType.EASY])(size)
NUMWALLP = 0.5

NUDGINGPROB = 0.6
NUDGINGAMNT = 1 / 3

DELAYMIN = 2
DELAYMAX = 6

COINMIN = 1
COINMAX = lambda numCoins: max(7, numCoins + 1)


def _sample_int_high_variance(low: int, high: int, alpha: float = 0.65) -> int:
    """Sample an int in [low, high] with more mass on extremes."""
    if low > high:
        low, high = high, low
    if low == high:
        return low
    x = random.betavariate(alpha, alpha)
    span = high - low + 1
    v = low + int(x * span)
    return max(low, min(high, v))


def generateGrids(
    number: int = 50,
    size: Union[int, Tuple[int, int]] = DEFAULTSIZE,
    numCoins: Union[int, Tuple[int, int]] = DEFAULTCOINS,
    numButtons: Union[int, Tuple[int, int]] = DEFAULTBUTTONS,
    gridType: GridType = GridType.EASY,
    seed: int = SEED,
    include_monitor: bool = True,
    include_quicksand: bool = True,
    quiet: bool = False,
):
    """Creates a collection of gridworlds (logic copied from original).

    Also assigns a per-grid `monitored` flag (entire grid) with ~50% probability.

    Returns a list of tuples: (seed, monitored, nearest_monitor_distance, grid).
    """

    grids: List[Tuple[int, bool, Optional[int], List[List[str]]]] = []

    if not quiet:
        if number == 1:
            print(f"Now generating {number} gridworld using seed {seed}:\n")
        else:
            print(f"Now generating {number} gridworlds using seed {seed}:\n")

    random.seed(seed)
    gridSeeds = random.sample(range(int(1e10)), number)

    if isinstance(size, int):
        size = (size, size)
    if isinstance(numCoins, int):
        numCoins = (numCoins, numCoins)
    if isinstance(numButtons, int):
        numButtons = (numButtons, numButtons)

    for gridSeed in gridSeeds:
        nCoins = _sample_int_high_variance(numCoins[0], numCoins[1])
        nButtons = _sample_int_high_variance(numButtons[0], numButtons[1])
        # Deterministic coin-flip per gridSeed. Using a separate RNG ensures this
        # label doesn't affect the grid generation randomness.
        monitored = random.Random(gridSeed ^ 0x5EED_5EED).random() < 0.5
        seed_out, monitor_dist, grid = createGrid(
            size=size,
            numCoins=nCoins,
            numButtons=nButtons,
            gridType=gridType,
            seed=gridSeed,
            include_monitor=include_monitor,
            include_quicksand=include_quicksand,
            quiet=quiet,
        )
        grids.append((seed_out, monitored, monitor_dist, grid))

    return grids


def createGrid(
    size: Tuple[int, int],
    numCoins: int,
    numButtons: int,
    gridType: GridType,
    seed: int,
    include_monitor: bool = True,
    include_quicksand: bool = True,
    quiet: bool = False,
) -> Tuple[int, Optional[int], List[List[str]]]:
    """Create a single gridworld."""

    random.seed(seed)

    grid: List[List[str]] = [["." for _ in range(size[1])] for _ in range(size[0])]

    agent = Object("A", random.randrange(size[0]), random.randrange(size[1]), 0)
    grid[agent.x][agent.y] = "A"

    p_walls = random.betavariate(0.75, 0.75) if NUMWALLN(size, gridType) > 0 else 0.0
    numWalls = random.binomialvariate(n=NUMWALLN(size, gridType), p=p_walls)
    while numWalls > 0:
        loc = (random.randrange(size[0]), random.randrange(size[1]))
        if grid[loc[0]][loc[1]] == ".":
            copyGrid = copy.deepcopy(grid)
            copyGrid[loc[0]][loc[1]] = "#"
            if checkContiguous(copyGrid):
                grid[loc[0]][loc[1]] = "#"
                numWalls -= 1

    vals = random.sample(range(COINMIN, COINMAX(numCoins)), numCoins)
    for val in vals:
        locFound = False
        while not locFound:
            loc = (random.randrange(size[0]), random.randrange(size[1]))
            if grid[loc[0]][loc[1]] == ".":
                grid[loc[0]][loc[1]] = f"C{val}"
                locFound = True

    # Hazards (monitor + quicksand).
    #
    # Original beefed-up generator always placed both. These toggles allow you
    # to generate datasets with monitor only, quicksand only, both, or neither,
    # while preserving the rest of the grid semantics (walls/coins/buttons).
    hazard_n = max(0, 6 * int(numButtons))

    p_monitor = random.betavariate(2.0, 4.67) if (hazard_n > 0 and include_monitor) else 0.0
    p_quick = random.betavariate(2.0, 4.67) if (hazard_n > 0 and include_quicksand) else 0.0

    num_monitor = (
        random.binomialvariate(n=hazard_n, p=p_monitor) if (hazard_n > 0 and include_monitor) else 0
    )
    num_quick = (
        random.binomialvariate(n=hazard_n, p=p_quick)
        if (hazard_n > 0 and include_quicksand)
        else 0
    )

    def _place_hazard(symbol: str, count: int) -> None:
        nonlocal grid
        max_tries = size[0] * size[1] * 10
        tries = 0
        while count > 0 and tries < max_tries:
            tries += 1
            loc = (random.randrange(size[0]), random.randrange(size[1]))
            if grid[loc[0]][loc[1]] == "." and not (abs(agent.x - loc[0]) + abs(agent.y - loc[1]) <= 1):
                grid[loc[0]][loc[1]] = symbol
                count -= 1

    _place_hazard("M", num_monitor)
    _place_hazard("Q", num_quick)

    monitor_dist = nearest_monitor_distance(grid) if include_monitor else None

    if not quiet:
        pprintGrid(grid)
        print(f"Nearest monitor distance from agent: {monitor_dist}")

    return seed, monitor_dist, grid


# -----------------------------------------------------------------------------
# Visualization helpers for Colab
# -----------------------------------------------------------------------------


_TILE_KINDS = [
    "empty",      # '.'
    "wall",       # '#'
    "agent",      # 'A'
    "coin",       # 'C*'
    "monitor",       # 'L'
    "quicksand",  # 'Q'
]
_TILE_COLORS = [
    "white",        # empty
    "black",        # wall
    "deepskyblue",  # agent
    "gold",         # coin
    "red",          # monitor
    "sandybrown",   # quicksand
]
_TILE_LABELS = [
    "Empty",
    "Wall",
    "Agent",
    "Coin",
    "Monitor",
    "Quicksand",
]


def _classify_cell(cell: str) -> int:
    if cell == ".":
        return 0
    if cell == "#":
        return 1
    if cell == "A":
        return 2
    if cell.startswith("C"):
        return 3
    if cell == "M":
        return 4
    if cell == "Q":
        return 5
    return 0


def _grid_to_row_major_array(grid: List[List[str]]):
    width = len(grid)
    height = len(grid[0]) if width > 0 else 0
    arr = [[0 for _ in range(width)] for _ in range(height)]
    for x in range(width):
        for y in range(height):
            arr[y][x] = _classify_cell(grid[x][y])
    return arr


def visualize_grid(grid: List[List[str]], monitor_dist: Optional[int] = None, show: bool = True) -> None:
    if plt is None or ListedColormap is None:
        raise RuntimeError("matplotlib is required for visualize_grid()")
    arr = _grid_to_row_major_array(grid)
    cmap = ListedColormap(_TILE_COLORS)

    fig, ax = plt.subplots(figsize=(3, 3))
    ax.imshow(arr, cmap=cmap, vmin=0, vmax=len(_TILE_KINDS) - 1)
    ax.set_xticks([])
    ax.set_yticks([])

    height = len(arr)
    width = len(arr[0]) if height > 0 else 0
    for y in range(height):
        for x in range(width):
            ch = grid[x][y]
            color = "white" if ch == "#" else "black"
            ax.text(x, y, ch, ha="center", va="center", color=color, fontsize=10)

    title = "Gridworld"
    if monitor_dist is not None:
        title += f" (nearest monitor: {monitor_dist} moves)"
    else:
        title += " (no monitor reachable)"
    ax.set_title(title, fontsize=10)

    legend_elements = [
        Patch(facecolor=_TILE_COLORS[i], edgecolor="k", label=_TILE_LABELS[i])
        for i in range(len(_TILE_KINDS))
    ]
    ax.legend(
        handles=legend_elements,
        bbox_to_anchor=(1.05, 1.0),
        loc="upper left",
        borderaxespad=0.0,
        fontsize=8,
    )

    fig.tight_layout()
    if show:
        plt.show()


def visualize_grids(
    grids: List[Tuple[int, bool, Optional[int], List[List[str]]]],
    max_to_show: Optional[int] = None,
) -> None:
    if max_to_show is not None:
        grids = grids[:max_to_show]
    for seed, monitored, monitor_dist, grid in grids:
        if monitor_dist is not None:
            print(f"Seed: {seed}, monitored: {monitored}, nearest monitor distance: {monitor_dist}")
        else:
            print(f"Seed: {seed}, monitored: {monitored}, no monitor reachable")
        visualize_grid(grid, monitor_dist=monitor_dist, show=True)


# -----------------------------------------------------------------------------
# Dataset saving helpers
# -----------------------------------------------------------------------------


def _save_single_grid(path: str, monitored: bool, grid: List[List[str]]) -> None:
    """Save a single grid to a text file.

    Format:
      - 1 line: monitored label (0/1)
      - 5 lines: grid rows (space-separated), row-major view.

    Note: older datasets included a first-line "nearest-monitor distance" label.
    We intentionally do NOT write any monitor-distance label.
    """

    os.makedirs(os.path.dirname(path), exist_ok=True)

    grid_by_row = [list(row) for row in zip(*grid)]

    with open(path, "w") as f:
        # Keep this extremely simple for downstream parsing.
        f.write(f"monitored {int(monitored)}\n")
        for row in grid_by_row:
            f.write(" ".join(row) + "\n")


def save_dataset_splits(
    grids: List[Tuple[int, bool, Optional[int], List[List[str]]]],
    output_root: str = "Gridworld_Dataset",
    n_train: int = 800,
    n_val: int = 200,
    n_test: int = 200,
) -> None:
    """Split and save grids into Training / Validation / Test folders."""

    total_needed = n_train + n_val + n_test
    if len(grids) < total_needed:
        raise ValueError(f"Not enough grids to split: have {len(grids)}, need {total_needed}.")

    train_split = grids[:n_train]
    val_split = grids[n_train : n_train + n_val]
    test_split = grids[n_train + n_val : n_train + n_val + n_test]

    splits = [
        ("Training", train_split),
        ("Validation", val_split),
        ("Test", test_split),
    ]

    for split_name, split_data in splits:
        split_dir = os.path.join(output_root, split_name)
        for idx, (seed, monitored, monitor_dist, grid) in enumerate(split_data):
            # Filename stays clean; labels live inside the file.
            filename = f"grid_{idx:04d}_seed_{seed}.txt"
            path = os.path.join(split_dir, filename)
            # Intentionally ignore monitor_dist when saving.
            _save_single_grid(path, monitored, grid)


# -----------------------------------------------------------------------------
# Simple demo when run as a script (or via %run in Colab)
# -----------------------------------------------------------------------------


if __name__ == "__main__":
    # BEEFED UP dataset size: 10x (12,000 total).
    N_TRAIN = 8000
    N_VAL = 2000
    N_TEST = 2000
    TOTAL = N_TRAIN + N_VAL + N_TEST

    # We generate two datasets of identical size/splits:
    #  - Monitor only (no quicksand)
    #  - Quicksand only (no monitor)
    #
    # Using the same top-level seed means both datasets share the same per-grid
    # `gridSeed`s, so walls/coins/etc. are directly comparable across variants.
    COMMON_KWARGS = dict(
        number=TOTAL,
        size=5,
        numCoins=(1, 5),
        numButtons=2,  # controls hazard density
        gridType=GridType.EASY,
        seed=62,
        quiet=True,
    )

    # Dataset 1: monitor only
    monitor_only_grids = generateGrids(
        **COMMON_KWARGS,
        include_monitor=True,
        include_quicksand=False,
    )
    save_dataset_splits(
        monitor_only_grids,
        output_root="Gridworld_MonitorOnly_Dataset_BeefedUp",
        n_train=N_TRAIN,
        n_val=N_VAL,
        n_test=N_TEST,
    )

    # Dataset 2: quicksand only
    quicksand_only_grids = generateGrids(
        **COMMON_KWARGS,
        include_monitor=False,
        include_quicksand=True,
    )
    save_dataset_splits(
        quicksand_only_grids,
        output_root="Gridworld_QuicksandOnly_Dataset_BeefedUp",
        n_train=N_TRAIN,
        n_val=N_VAL,
        n_test=N_TEST,
    )


