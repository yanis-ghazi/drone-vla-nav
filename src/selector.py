import re

import numpy as np
from scipy import ndimage

from .astar import astar, path_length
from .generate import EIGHT, LANDMARKS, N_POINTS, waypoints
from .instructions import OBJECT_WORDS
from .metrics import ade, fde, reached
from .terrain import BLOCKED, CID, class_costs, collides, cost_map, sample_segments, violates

FEATURES = ["consensus", "box_gap", "cost", "collision", "violation", "turn", "irregularity"]
WORD_TO_LANDMARK = {w: k for k, words in OBJECT_WORDS.items() for w in words}


def parse_constraint(instruction):
    text = instruction.lower()
    if re.search(r"grass|lawn", text):
        return "avoid_grass"
    if re.search(r"paved|pavement|asphalt", text):
        return "paved_only"
    return None


def clear_marker(grid, start, r=3):
    yy, xx = np.mgrid[:grid.shape[0], :grid.shape[1]]
    d = np.hypot(xx - start[0], yy - start[1])
    ring = grid[(d > r) & (d <= r + 3)]
    ring = ring[~BLOCKED[ring]]
    out = grid.copy()
    out[d <= r] = np.bincount(ring).argmax() if len(ring) else CID["paved-area"]
    return out


def margin_cost(grid, constraint, start, margin=0, penalty=20.0, keep_r=4):
    cost = cost_map(grid, constraint)
    free = np.isfinite(cost)
    yy, xx = np.mgrid[:grid.shape[0], :grid.shape[1]]
    near = free & (ndimage.distance_transform_edt(free) <= margin) & (np.hypot(xx - start[0], yy - start[1]) > keep_r)
    cost[near] += penalty
    return cost, near


def path_to_traj(path, cost, near):
    check = cost.copy()
    check[near] = np.inf
    p = np.asarray(path)
    check[p[:, 1], p[:, 0]] = cost[p[:, 1], p[:, 0]]
    traj = waypoints(path, check)
    if traj is None:
        idx = np.linspace(0, len(path) - 1, N_POINTS + 1)[1:].round().astype(int)
        traj = p[idx]
    return traj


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


def box_distance(point, box):
    x0, y0, x1, y1 = box
    return float(np.hypot(max(x0 - point[0], 0, point[0] - x1), max(y0 - point[1], 0, point[1] - y1)))


def features(cands, start, grid, constraint, box=None):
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
            box_distance(end, box) / 100 if box is not None else 0.0,
            float(np.where(np.isfinite(cost), cost, 0).mean()) / 10,
            float(BLOCKED[on].mean()),
            float((~allowed[on] & ~BLOCKED[on]).mean()),
            max_turn(c, start),
            irregularity(c, start),
        ])
    return np.array(rows)


def select(cands, start, grid, constraint, weights, box=None):
    if len(cands) == 1:
        return 0
    return int(np.argmin(features(cands, start, grid, constraint, box) @ np.asarray(weights)))


def straight_line(start, goal, n=N_POINTS):
    t = np.arange(1, n + 1)[:, None] / n
    return np.rint(np.asarray(start) + t * (np.asarray(goal) - np.asarray(start))).astype(int)


def qwen_box_to_grid(box):
    return tuple(int(np.clip(v // 10, 0, 99)) for v in box)


def plan_to_box(box, start, grid, constraint, noun=None, margin=0, penalty=20.0):
    cost, near = margin_cost(grid, constraint, start, margin, penalty)
    sx, sy = start
    cost[sy, sx] = min(cost[sy, sx], 1.0)
    x0, y0, x1, y1 = box
    target = np.zeros(grid.shape, bool)
    target[y0:y1 + 1, x0:x1 + 1] = True
    if noun in WORD_TO_LANDMARK:
        obj = target & np.isin(grid, LANDMARKS[WORD_TO_LANDMARK[noun]][0])
        if obj.sum() >= 2:
            target = obj
    comp, _ = ndimage.label(np.isfinite(cost), EIGHT)
    dist = ndimage.distance_transform_edt(~target)
    dist[comp != comp[sy, sx]] = np.inf
    if not np.isfinite(dist).any():
        return straight_line(start, ((x0 + x1) // 2, (y0 + y1) // 2))
    band = np.argwhere(dist <= dist.min() + 0.5)
    gy, gx = band[np.argmin(np.hypot(band[:, 0] - sy, band[:, 1] - sx))]
    if (gx, gy) == (sx, sy):
        return np.tile([gx, gy], (N_POINTS, 1))
    path = astar(cost, (sx, sy), (int(gx), int(gy)))
    if path is None:
        return straight_line(start, (gx, gy))
    return path_to_traj(path, cost, near)


def astar_baseline(start, goal, grid, margin=0, penalty=20.0):
    cost, near = margin_cost(grid, None, start, margin, penalty)
    path = astar(cost, tuple(start), tuple(goal))
    if path is None:
        return straight_line(start, goal)
    return path_to_traj(path, cost, near)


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
