import re

import numpy as np

from .astar import astar, path_length
from .generate import N_POINTS, waypoints
from .metrics import ade, fde, reached
from .terrain import BLOCKED, class_costs, collides, cost_map, sample_segments, violates

FEATURES = ["consensus", "cost", "collision", "violation", "turn", "irregularity"]


def parse_constraint(instruction):
    text = instruction.lower()
    if re.search(r"grass|lawn", text):
        return "avoid_grass"
    if re.search(r"paved|pavement|asphalt", text):
        return "paved_only"
    return None


def max_turn(points, start):
    p = np.vstack([start, points]).astype(float)
    d = np.diff(p, axis=0)
    d = d[np.linalg.norm(d, axis=1) > 0]
    if len(d) < 2:
        return 0.0
    a, b = d[:-1], d[1:]
    cos = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    return float(np.arccos(np.clip(cos, -1, 1)).max() / np.pi)


def irregularity(points, start):
    seg = np.linalg.norm(np.diff(np.vstack([start, points]).astype(float), axis=0), axis=1)
    return float(seg.std() / (seg.mean() + 1e-6))


def features(cands, start, grid, constraint):
    ends = np.array([c[-1] for c in cands], float)
    center = np.median(ends, axis=0)
    base = cost_map(grid)
    allowed = np.isfinite(class_costs(constraint))
    rows = []
    for c, end in zip(cands, ends):
        cells = sample_segments(c, start)
        on = grid[cells[:, 1], cells[:, 0]]
        cost = base[cells[:, 1], cells[:, 0]]
        rows.append([
            np.linalg.norm(end - center) / 100,
            float(np.where(np.isfinite(cost), cost, 0).mean()) / 10,
            float(BLOCKED[on].mean()),
            float((~allowed[on] & ~BLOCKED[on]).mean()),
            max_turn(c, start),
            irregularity(c, start),
        ])
    return np.array(rows)


def select(cands, start, grid, constraint, weights):
    if len(cands) == 1:
        return 0
    return int(np.argmin(features(cands, start, grid, constraint) @ np.asarray(weights)))


def straight_line(start, goal, n=N_POINTS):
    t = np.arange(1, n + 1)[:, None] / n
    return np.rint(np.asarray(start) + t * (np.asarray(goal) - np.asarray(start))).astype(int)


def astar_baseline(start, goal, grid):
    cost = cost_map(grid)
    path = astar(cost, tuple(start), tuple(goal))
    if path is None:
        return straight_line(start, goal)
    traj = waypoints(path, cost)
    if traj is None:
        idx = np.linspace(0, len(path) - 1, N_POINTS + 1)[1:].round().astype(int)
        traj = np.asarray(path)[idx]
    return traj


def evaluate(traj, rec, gt_grid, radius=5):
    if traj is None:
        return {"valid": False, "success": False, "collision": np.nan, "violation": np.nan,
                "ade": np.nan, "fde": np.nan, "length_ratio": np.nan, "safe_success": False}
    c = rec["spec"]["constraint"]
    col = collides(gt_grid, traj, rec["start"])
    vio = violates(gt_grid, traj, c, rec["start"])
    ok = reached(traj, rec["goal"], radius)
    return {"valid": True, "success": ok, "collision": col, "violation": vio,
            "ade": ade(traj, rec["traj"]), "fde": fde(traj, rec["traj"]),
            "length_ratio": path_length(traj, rec["start"]) / max(path_length(rec["traj"], rec["start"]), 1e-6),
            "safe_success": ok and not col and not vio}
