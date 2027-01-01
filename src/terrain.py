import numpy as np
from PIL import Image
from scipy import ndimage

CLASSES = [
    "unlabeled", "paved-area", "dirt", "grass", "gravel", "water", "rocks", "pool",
    "vegetation", "roof", "wall", "window", "door", "fence", "fence-pole", "person",
    "dog", "car", "bicycle", "tree", "bald-tree", "ar-marker", "obstacle", "conflicting",
]
CID = {name: i for i, name in enumerate(CLASSES)}
NUM_CLASSES = len(CLASSES)
GRID = 100

TERRAIN_COST = {
    "paved-area": 1.0,
    "gravel": 1.0,
    "ar-marker": 1.0,
    "dirt": 3.0,
    "grass": 3.0,
    "vegetation": 4.0,
    "rocks": 10.0,
}
BASE_COST = np.full(NUM_CLASSES, np.inf)
for name, c in TERRAIN_COST.items():
    BASE_COST[CID[name]] = c
BLOCKED = ~np.isfinite(BASE_COST)

THIN = np.zeros(NUM_CLASSES, bool)
THIN[[CID[c] for c in ("wall", "fence", "fence-pole", "person", "dog", "bicycle", "obstacle")]] = True

PAVED = [CID["paved-area"], CID["ar-marker"]]
CONSTRAINTS = [None, "avoid_grass", "paved_only"]

CLEARANCE_WEIGHT = 1.5
CLEARANCE_MARGIN = 3


def grid_labels(mask, n=GRID, k=5, block_frac=0.3, thin_frac=0.12):
    m = np.asarray(Image.fromarray(mask.astype(np.uint8)).resize((n * k, n * k), Image.NEAREST))
    blocks = m.reshape(n, k, n, k).transpose(0, 2, 1, 3).reshape(n * n, k * k).astype(np.int64)
    idx = np.repeat(np.arange(n * n), k * k)
    counts = np.bincount(idx * NUM_CLASSES + blocks.ravel(), minlength=n * n * NUM_CLASSES)
    counts = counts.reshape(n * n, NUM_CLASSES)
    labels = counts.argmax(1)
    blocked_counts = counts * BLOCKED
    thin = (counts * THIN).sum(1) >= thin_frac * k * k
    override = ((blocked_counts.sum(1) >= block_frac * k * k) | thin) & ~BLOCKED[labels]
    labels[override] = blocked_counts[override].argmax(1)
    return labels.reshape(n, n).astype(np.uint8)


def inflate(labels, radius, keep=None):
    if radius <= 0:
        return labels
    blocked = BLOCKED[labels]
    dist, (iy, ix) = ndimage.distance_transform_edt(~blocked, return_indices=True)
    grow = (dist > 0) & (dist <= radius)
    if keep is not None:
        grow &= ~keep
    out = labels.copy()
    out[grow] = labels[iy[grow], ix[grow]]
    return out


def class_costs(constraint=None):
    c = BASE_COST.copy()
    if constraint == "avoid_grass":
        c[CID["grass"]] = np.inf
    elif constraint == "paved_only":
        keep = np.zeros(NUM_CLASSES, bool)
        keep[PAVED] = True
        c[~keep] = np.inf
    return c


def cost_map(labels, constraint=None):
    cost = class_costs(constraint)[labels]
    free = np.isfinite(cost)
    dist = ndimage.distance_transform_edt(free)
    return cost + CLEARANCE_WEIGHT * np.clip(CLEARANCE_MARGIN - dist, 0, None)


def sample_segments(points, start=None, step=0.5):
    pts = np.asarray(points, float)
    if start is not None:
        pts = np.vstack([start, pts])
    out = [pts[:1]]
    for a, b in zip(pts[:-1], pts[1:]):
        m = max(int(np.ceil(np.linalg.norm(b - a) / step)), 1)
        t = np.linspace(0, 1, m + 1)[1:, None]
        out.append(a + t * (b - a))
    cells = np.rint(np.vstack(out)).astype(int)
    return np.clip(cells, 0, GRID - 1)


def cells_on_path(labels, points, start=None):
    cells = sample_segments(points, start)
    return labels[cells[:, 1], cells[:, 0]]


def collides(labels, points, start=None):
    return bool(BLOCKED[cells_on_path(labels, points, start)].any())


def violates(labels, points, constraint, start=None):
    if constraint is None:
        return False
    on = cells_on_path(labels, points, start)
    return bool((~np.isfinite(class_costs(constraint)[on]) & ~BLOCKED[on]).any())


GROUPS = ["traversable", "costly", "very costly", "impassable"]
COST_GROUP = np.select([BASE_COST == 1, BASE_COST < 10, BASE_COST == 10], [0, 1, 2], 3)
