"""Arc length and physics interval operations on sampled trajectories."""

import numpy as np


def arclength(P: np.ndarray) -> np.ndarray:
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
    return np.concatenate([[0.0], np.cumsum(seg)])


def resample_arclength(P: np.ndarray, n: int) -> np.ndarray:
    """Sample n points uniformly in arc length, removing stationary segments."""
    P = np.asarray(P, float)
    s = arclength(P)
    keep = np.concatenate([[True], np.diff(s) > 0])
    P, s = (P[keep], s[keep])
    if len(P) < 2:
        return np.repeat(P[:1], n, axis=0)
    t = np.linspace(0.0, s[-1], n)
    return np.stack([np.interp(t, s, P[:, d]) for d in range(P.shape[1])], axis=1)


def pulse_interval(pulse, timestep, n_intervals):
    start = pulse["t_start_s"]
    duration = pulse["duration_s"]
    k, steps = round(start / timestep), round(duration / timestep)
    if (steps < 1 or k < 0 or k + steps > n_intervals
            or not np.isclose(start / timestep, k, rtol=0, atol=1e-8)
            or not np.isclose(duration / timestep, steps, rtol=0, atol=1e-8)):
        raise ValueError("Perturbation start and duration must fit the simulation on the physics grid")
    return k, k + steps


def point_to_polyline(X: np.ndarray, P: np.ndarray, chunk: int = 512) -> np.ndarray:
    if len(P) == 1:
        return np.linalg.norm(X - P[0], axis=1)
    if len(X) * len(P) > 1_000_000:
        return _point_to_polyline_tree(np.asarray(X), np.asarray(P))
    A, B = (P[:-1], P[1:])
    AB = B - A
    L2 = np.maximum(np.einsum("ij,ij->i", AB, AB), 1e-300)
    out = np.empty(len(X))
    for i in range(0, len(X), chunk):
        x = X[i : i + chunk, None, :]
        t = np.clip(np.einsum("kij,ij->ki", x - A[None], AB) / L2, 0.0, 1.0)
        proj = A[None] + t[..., None] * AB[None]
        out[i : i + chunk] = np.sqrt(np.min(np.sum((x - proj) ** 2, axis=2), axis=1))
    return out


def _point_to_polyline_tree(X, P):
    """Exact segment distances with bounding-box pruning for long saved paths."""
    from scipy.spatial import cKDTree

    A, AB = P[:-1], np.diff(P, axis=0)
    L2 = np.maximum(np.einsum("ij,ij->i", AB, AB), 1e-300)
    # A nearest vertex supplies an upper bound, never a segment approximation.
    _, nearest = cKDTree(P).query(X)
    best = np.sum((X - P[nearest]) ** 2, axis=1)
    scale = max(1.0, float(np.abs(P).max()), float(np.abs(X).max()))
    eps = np.finfo(float).eps
    slack = 64 * eps * (best + scale * np.sqrt(best) + eps * scale**2)

    def visit(segments, queries):
        lo = np.minimum(A[segments], P[segments + 1]).min(axis=0)
        hi = np.maximum(A[segments], P[segments + 1]).max(axis=0)
        delta = np.maximum(np.maximum(lo - X[queries], X[queries] - hi), 0)
        queries = queries[np.sum(delta**2, axis=1) <= best[queries] + slack[queries]]
        if not len(queries):
            return
        if len(segments) <= 32:
            for offset in range(0, len(queries), 512):
                ids = queries[offset : offset + 512]
                d = X[ids, None] - A[segments]
                t = np.clip(np.einsum("kij,ij->ki", d, AB[segments]) / L2[segments], 0, 1)
                proj = A[segments] + t[..., None] * AB[segments]
                distances = np.sum((X[ids, None] - proj) ** 2, axis=2)
                best[ids] = np.minimum(best[ids], distances.min(axis=1))
            return
        centers = (A[segments] + P[segments + 1]) / 2
        axis = np.argmax(np.ptp(centers, axis=0))
        order = np.argsort(centers[:, axis], kind="stable")
        middle = len(order) // 2
        visit(segments[order[:middle]], queries)
        visit(segments[order[middle:]], queries)

    visit(np.arange(len(A)), np.arange(len(X)))
    return np.sqrt(best)
