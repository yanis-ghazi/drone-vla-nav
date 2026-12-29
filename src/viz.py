import textwrap

import numpy as np

from .terrain import GRID


def to_px(points, size=512):
    return (np.asarray(points, float) + 0.5) * size / GRID


def plot_sample(ax, image, record, candidates=(), chosen=None, title=True):
    size = image.size[0] if hasattr(image, "size") else image.shape[1]
    ax.imshow(image)
    start = to_px([record["start"]], size)
    for c in candidates:
        p = np.vstack([start, to_px(c, size)])
        ax.plot(p[:, 0], p[:, 1], color="0.75", lw=1, alpha=0.8)
    ref = np.vstack([start, to_px(record["traj"], size)])
    ax.plot(ref[:, 0], ref[:, 1], "--", color="white", lw=2)
    ax.plot(ref[:, 0], ref[:, 1], "o", color="white", ms=3)
    if chosen is not None:
        p = np.vstack([start, to_px(chosen, size)])
        ax.plot(p[:, 0], p[:, 1], "-o", color="#ff8c00", lw=2, ms=3)
    g = to_px([record["goal"]], size)[0]
    ax.plot(*g, "*", color="yellow", ms=14, mec="black")
    if title:
        ax.set_title("\n".join(textwrap.wrap(record["instruction"], 42)), fontsize=8)
    ax.axis("off")
