import json
import os
from multiprocessing import Pool

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from .astar import astar
from .instructions import render_instruction
from .terrain import CID, GRID, NUM_CLASSES, PAVED, cost_map, grid_labels, sample_segments, violates

LANDMARKS = {
    "car": ([CID["car"]], 6),
    "tree": ([CID["tree"], CID["bald-tree"]], 15),
    "building": ([CID["roof"]], 40),
    "pool": ([CID["pool"]], 20),
    "person": ([CID["person"]], 3),
    "bicycle": ([CID["bicycle"]], 3),
}
CONSTRAINT_PROBS = {None: 0.4, "avoid_grass": 0.3, "paved_only": 0.3}
LANDMARK_WEIGHTS = {"car": 1.0, "tree": 1.0, "building": 1.0, "pool": 1.0, "person": 0.4, "bicycle": 0.4}
IMG_SIZE = 512
N_POINTS = 8
MIN_DIST = 25
MAX_GOAL_GAP = 4
EIGHT = np.ones((3, 3), bool)


def load_pair(img_path, mask_path, scale=4):
    img = Image.open(img_path)
    size = (img.size[0] // scale, img.size[1] // scale)
    img.draft("RGB", size)
    img = img.convert("RGB").resize(size, Image.BILINEAR)
    mask = np.asarray(Image.open(mask_path).resize(size, Image.NEAREST))
    if mask.ndim == 3:
        mask = mask[..., 0]
    return np.asarray(img), mask


def find_landmarks(labels):
    found = []
    for name, (ids, min_area) in LANDMARKS.items():
        comp, n = ndimage.label(np.isin(labels, ids), EIGHT)
        for k in range(1, n + 1):
            m = comp == k
            area = int(m.sum())
            if area < 2:
                continue
            ys, xs = np.nonzero(m)
            found.append({"landmark": name, "mask": m, "area": area, "big": area >= min_area,
                          "centroid": (xs.mean(), ys.mean()), "cells": (xs, ys)})
    return found


def region_of(centroid, margin=4):
    third = GRID / 3
    cx, cy = centroid
    col, row = min(int(cx // third), 2), min(int(cy // third), 2)
    near_line = any(abs(v - b) < margin for v in (cx, cy) for b in (third, 2 * third))
    return (row, col), not near_line


def distance_to(inst, point):
    xs, ys = inst["cells"]
    return float(np.hypot(xs - point[0], ys - point[1]).min())


def reference_options(target, others, start):
    opts = []
    if not others:
        opts.append({"kind": "unique"})
    region, clear = region_of(target["centroid"])
    if clear and all(region_of(o["centroid"])[0] != region for o in others):
        opts.append({"kind": "region", "region": list(region)})
    if others:
        d_t = distance_to(target, start)
        d_o = [distance_to(o, start) for o in others]
        if 1.5 * d_t < min(d_o):
            opts.append({"kind": "closest"})
        if d_t > 1.5 * max(d_o):
            opts.append({"kind": "farthest"})
        if target["landmark"] in ("building", "pool", "tree") and \
                target["area"] >= 1.5 * max(o["area"] for o in others):
            opts.append({"kind": "largest"})
    return opts


def constraint_allowed(labels, constraint):
    frac = np.bincount(labels.ravel(), minlength=NUM_CLASSES) / labels.size
    if constraint == "avoid_grass":
        return frac[CID["grass"]] > 0.05
    if constraint == "paved_only":
        return frac[PAVED].sum() > 0.1
    return True


def draw_task(rng, keep_inactive=0.3):
    names = list(CONSTRAINT_PROBS)
    constraint = names[rng.choice(len(names), p=list(CONSTRAINT_PROBS.values()))]
    return constraint, constraint is not None and rng.random() > keep_inactive


def pick_target(targets, rng):
    types = sorted({t["landmark"] for t in targets})
    w = np.array([LANDMARK_WEIGHTS[t] for t in types])
    kind = types[rng.choice(len(types), p=w / w.sum())]
    same = [t for t in targets if t["landmark"] == kind]
    return same[rng.integers(len(same))]


def sample_from_crop(labels, rng, task, landmarks=None, tries=20):
    constraint, need_active = task
    landmarks = find_landmarks(labels) if landmarks is None else landmarks
    targets = [t for t in landmarks if t["big"]]
    if not targets or not constraint_allowed(labels, constraint):
        return None
    cost = cost_map(labels, constraint)
    passable = np.isfinite(cost)
    comp, _ = ndimage.label(passable, EIGHT)
    starts = np.argwhere(passable[3:-3, 3:-3]) + 3
    if len(starts) == 0:
        return None
    for _ in range(tries):
        sy, sx = starts[rng.integers(len(starts))]
        target = pick_target(targets, rng)
        others = [o for o in landmarks if o["landmark"] == target["landmark"] and o is not target]
        opts = reference_options(target, others, (sx, sy))
        if not opts:
            continue
        dist = ndimage.distance_transform_edt(~target["mask"])
        dist[comp != comp[sy, sx]] = np.inf
        if dist.min() > MAX_GOAL_GAP:
            continue
        band = np.argwhere(dist <= dist.min() + 0.5)
        gy, gx = band[np.argmin(np.hypot(band[:, 0] - sy, band[:, 1] - sx))]
        if np.hypot(gx - sx, gy - sy) < MIN_DIST:
            continue
        path = astar(cost, (sx, sy), (gx, gy))
        if path is None:
            continue
        traj = waypoints(path, cost)
        if traj is None:
            continue
        active = None
        if constraint is not None:
            free_path = astar(cost_map(labels), (sx, sy), (gx, gy))
            active = free_path is not None and violates(labels, free_path, constraint)
            if need_active and not active:
                continue
        spec = {**opts[rng.integers(len(opts))], "landmark": target["landmark"],
                "constraint": constraint}
        return {"start": [int(sx), int(sy)], "goal": [int(gx), int(gy)],
                "traj": traj.tolist(), "spec": spec,
                "constraint_active": active}
    return None


def segment_ok(cost, a, b):
    cells = sample_segments([b], start=a)
    return bool(np.isfinite(cost[cells[:, 1], cells[:, 0]]).all())


def waypoints(path, cost, n=N_POINTS, window=6):
    p = np.asarray(path)
    ideal = resample_indices(p, n)
    chosen, prev = [], 0
    for k, t in enumerate(ideal):
        if k == n - 1:
            cands = [len(p) - 1]
        else:
            cands = sorted(range(max(prev + 1, t - window), min(len(p) - 1, t + window + 1)),
                           key=lambda j: abs(j - t))
        j = next((j for j in cands if segment_ok(cost, p[prev], p[j])), None)
        if j is None:
            return None
        chosen.append(j)
        prev = j
    return p[chosen].astype(int)


def resample_indices(p, n):
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
    return np.clip(np.searchsorted(s, s[-1] * np.arange(1, n + 1) / n - 1e-9), 0, len(p) - 1).tolist()


def draw_robot(im, start, r=9):
    s = im.size[0] / GRID
    cx, cy = (start[0] + 0.5) * s, (start[1] + 0.5) * s
    d = ImageDraw.Draw(im)
    d.ellipse([cx - r - 3, cy - r - 3, cx + r + 3, cy + r + 3], fill=(255, 255, 255))
    d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(255, 0, 255))
    return im


def generate_for_image(img_path, mask_path, image_id, n, seed, out_dir, per_crop=3):
    rng = np.random.default_rng(seed)
    img, mask = load_pair(img_path, mask_path)
    h, w = mask.shape
    records, grids = [], []
    task, misses = draw_task(rng), 0
    for _ in range(n * 15):
        if len(records) >= n:
            break
        side = int(rng.uniform(0.55, 1.0) * min(h, w))
        x0, y0 = int(rng.integers(0, w - side + 1)), int(rng.integers(0, h - side + 1))
        labels = grid_labels(mask[y0:y0 + side, x0:x0 + side])
        landmarks = find_landmarks(labels)
        crop = Image.fromarray(img[y0:y0 + side, x0:x0 + side]).resize((IMG_SIZE, IMG_SIZE), Image.LANCZOS)
        for _ in range(per_crop):
            s = sample_from_crop(labels, rng, task, landmarks)
            if s is None:
                misses += 1
                if misses >= 10:
                    task, misses = draw_task(rng), 0
                break
            task, misses = draw_task(rng), 0
            sid = f"{image_id}_{len(records):03d}"
            draw_robot(crop.copy(), s["start"]).save(os.path.join(out_dir, sid + ".jpg"), quality=92)
            s.update(id=sid, image=sid + ".jpg", source=image_id, crop=[x0, y0, side],
                     instruction=render_instruction(s["spec"], rng),
                     instruction_unseen=render_instruction(s["spec"], rng, unseen=True))
            records.append(s)
            grids.append(labels)
            if len(records) >= n:
                break
    return records, grids


def build_split(pairs, n_per_image, out_root, split, seed=0, workers=4):
    out_dir = os.path.join(out_root, split)
    os.makedirs(out_dir, exist_ok=True)
    jobs = [(img, mask, iid, n_per_image, seed * 100000 + k, out_dir)
            for k, (iid, img, mask) in enumerate(pairs)]
    with Pool(workers) as pool:
        results = pool.starmap(generate_for_image, jobs)
    records = [r for recs, _ in results for r in recs]
    grids = np.stack([g for _, gs in results for g in gs]).astype(np.uint8)
    with open(os.path.join(out_root, f"{split}.jsonl"), "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    np.save(os.path.join(out_root, f"{split}_grids.npy"), grids)
    return records, grids


def load_split(out_root, split):
    with open(os.path.join(out_root, f"{split}.jsonl")) as f:
        records = [json.loads(line) for line in f]
    return records, np.load(os.path.join(out_root, f"{split}_grids.npy"))


def target_box(rec, grid):
    insts = [t for t in find_landmarks(grid) if t["landmark"] == rec["spec"]["landmark"] and t["big"]]
    gx, gy = rec["goal"]
    t = min(insts, key=lambda t: np.hypot(t["cells"][0] - gx, t["cells"][1] - gy).min())
    xs, ys = t["cells"]
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
