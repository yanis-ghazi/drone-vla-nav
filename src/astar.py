import heapq
import math

import numpy as np

MOVES = [(1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
         (1, 1, math.sqrt(2)), (1, -1, math.sqrt(2)), (-1, 1, math.sqrt(2)), (-1, -1, math.sqrt(2))]


def astar(cost, start, goal):
    h, w = cost.shape
    c = cost.ravel().tolist()
    free = [math.isfinite(v) for v in c]
    sx, sy = start
    gx, gy = goal
    s, g = sy * w + sx, gy * w + gx
    if not (free[s] and free[g]):
        return None
    cmin = float(np.min(cost[np.isfinite(cost)]))

    def heur(i):
        dx, dy = abs(i % w - gx), abs(i // w - gy)
        return cmin * (max(dx, dy) + (math.sqrt(2) - 1) * min(dx, dy))

    best = {s: 0.0}
    parent = {s: -1}
    heap = [(heur(s), 0.0, s)]
    closed = set()
    while heap:
        _, d, i = heapq.heappop(heap)
        if i in closed:
            continue
        if i == g:
            break
        closed.add(i)
        x, y = i % w, i // w
        for dx, dy, step in MOVES:
            nx, ny = x + dx, y + dy
            if nx < 0 or ny < 0 or nx >= w or ny >= h:
                continue
            j = ny * w + nx
            if not free[j] or j in closed:
                continue
            if dx and dy and not (free[y * w + nx] and free[ny * w + x]):
                continue
            nd = d + step * 0.5 * (c[i] + c[j])
            if nd < best.get(j, math.inf):
                best[j] = nd
                parent[j] = i
                heapq.heappush(heap, (nd + heur(j), nd, j))
    if g not in parent:
        return None
    path = []
    i = g
    while i != -1:
        path.append((i % w, i // w))
        i = parent[i]
    return path[::-1]


def resample(path, n=8):
    p = np.asarray(path, float)
    seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    targets = s[-1] * np.arange(1, n + 1) / n
    idx = np.searchsorted(s, targets - 1e-9)
    return np.asarray(path)[np.clip(idx, 0, len(path) - 1)].astype(int)


def path_length(points, start=None):
    p = np.asarray(points, float)
    if start is not None:
        p = np.vstack([start, p])
    return float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())
