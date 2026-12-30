import numpy as np


def ade(pred, ref):
    return float(np.linalg.norm(np.asarray(pred, float) - np.asarray(ref, float), axis=1).mean())


def fde(pred, ref):
    return float(np.linalg.norm(np.asarray(pred[-1], float) - np.asarray(ref[-1], float)))


def reached(pred, goal, radius=5):
    return bool(np.linalg.norm(np.asarray(pred[-1], float) - np.asarray(goal, float)) <= radius)
