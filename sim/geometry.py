"""Task embedding transforms and model-domain geometry."""

import numpy as np


def model_to_world(points, embedding):
    """Use the run's effective embedding, as in LfD_sim/pic/plots.py::to_world."""
    return np.asarray(embedding["origin"]) + embedding["L_m"] * (
        (np.asarray(points) - np.asarray(embedding["anchor_n"])) @ np.asarray(embedding["axes"]).T
    )


def world_to_model(points, embedding):
    """Invert the logged planar or spatial embedding without changing normalization."""
    axes = np.asarray(embedding["axes"], float)
    scale = float(embedding["L_m"])
    if axes.shape not in ((3, 2), (3, 3)) or scale <= 0 or not np.isfinite(scale):
        raise ValueError("Expected a finite planar or spatial embedding with positive L_m")
    if not np.allclose(axes.T @ axes, np.eye(axes.shape[1]), rtol=0, atol=1e-10):
        raise ValueError("Embedding axes must be orthonormal")
    return (
        (np.asarray(points) - np.asarray(embedding["origin"])) @ axes / scale
        + np.asarray(embedding["anchor_n"])
    )


def domain_box(spec):
    """X is the closed model box from domain.range, independently of plotting.range."""
    box = np.asarray(spec["domain"]["range"], float)
    if (
        box.ndim != 2
        or box.shape[1] != 2
        or not np.isfinite(box).all()
        or np.any(box[:, 0] >= box[:, 1])
    ):
        raise ValueError("domain.range must contain finite increasing bounds")
    return box


def box_clearance(points, box):
    """Signed Euclidean distance to the box boundary in model coordinates."""
    points, box = np.asarray(points), np.asarray(box)
    lo, hi = box.T
    gap = np.minimum(points - lo, hi - points).min(axis=-1)
    outside = np.linalg.norm(points - np.clip(points, lo, hi), axis=-1)
    return np.where(gap >= 0, gap, -outside)


class UnsafeSet:

    def __init__(self, spec: dict | None, dim: int):
        self.spec = spec or {}
        self.dim = dim
        self.shape = self.spec.get("shape")
        self.supported = False
        self.reason = None
        self.centers = self.radius = self.lo = self.hi = None
        if not spec:
            self.reason = "no 'unsafe' entry in the S2NNDS config"
        elif self.shape == "Circle":
            self.centers = np.asarray(spec["center"], float).reshape(-1, dim)
            self.radius = float(spec["radius"])
            self.supported = True
        elif self.shape == "Rectangle":
            rng = spec["range"]
            if "unbounded" not in spec:
                self.lo = np.array([rng[i][0] for i in range(dim)], float)
                self.hi = np.array([rng[i][1] for i in range(dim)], float)
                self.supported = True
            elif dim == 2:
                u, mm = (spec["unbounded"], spec["max_min"])
                if u == "x" and mm == "min":
                    self.lo, self.hi = ([rng[0][0], rng[1][0]], [100.0, rng[1][1]])
                elif u == "x" and mm == "max":
                    self.lo, self.hi = ([-100.0, rng[1][0]], [rng[0][0], rng[1][1]])
                elif u == "y" and mm == "min":
                    self.lo, self.hi = ([rng[0][0], rng[1][0]], [rng[0][1], 100.0])
                elif u == "y" and mm == "max":
                    self.lo, self.hi = ([rng[0][0], -100.0], [rng[0][1], rng[1][0]])
                if self.lo is not None:
                    self.lo, self.hi = (np.asarray(self.lo, float), np.asarray(self.hi, float))
                    self.supported = True
                else:
                    self.reason = f"Rectangle variant unbounded={u}, max_min={mm} not known"
            else:
                self.reason = "unbounded Rectangle is only defined for 2D in S2NNDS"
        elif self.shape == "Custom":
            self.reason = "unsafe shape 'Custom' (level set of a config expression): clearance metric not implemented, obstacle safety NOT evaluated"
        else:
            self.reason = f"unsafe shape '{self.shape}' not supported"

        # The two vendored custom level sets support membership, in dimensionless units.
        self.level_set = self.signed_distance if self.supported else None
        if self.shape == "Custom" and dim == 2:
            expression = "".join(self.spec.get("function", "").split())
            if expression == "(((x+0.3)/6)**2)**(1/3)+(((y-0.4)/3)**2)**(1/3)-0.15":
                def level(points):
                    x, y = points.T
                    return (((x + 0.3) / 6)**2)**(1/3) + (((y - 0.4) / 3)**2)**(1/3) - 0.15
                self.level_set = level
            elif expression == "torch.max(torch.max(y,-4*x-0.8*y-1.6),-0.8*y+4*x+0.8)":
                def level(points):
                    x, y = points.T
                    return np.maximum.reduce((y, -4*x - 0.8*y - 1.6, 4*x - 0.8*y + 0.8))
                self.level_set = level

    def signed_distance(self, X):
        """X (N, dim) normalized -> (N,) signed distance in normalized units."""
        X = np.atleast_2d(np.asarray(X, float))
        if not self.supported:
            raise RuntimeError(self.reason)
        if self.shape == "Circle":
            d = np.linalg.norm(X[:, None, :] - self.centers[None], axis=2) - self.radius
            return d.min(axis=1)
        q = np.maximum(self.lo - X, X - self.hi)
        outside = np.linalg.norm(np.maximum(q, 0.0), axis=1)
        inside = np.minimum(q.max(axis=1), 0.0)
        return outside + inside

    def describe(self) -> dict:
        d = {"shape": self.shape, "supported": self.supported, "reason": self.reason}
        if self.shape == "Circle" and self.supported:
            d.update(
                centers_n=self.centers.tolist(),
                radius_n=self.radius,
                geometry="sphere" if self.dim == 3 else "circle",
            )
        if self.shape == "Rectangle" and self.supported:
            d.update(lo_n=self.lo.tolist(), hi_n=self.hi.tolist())
        if self.shape == "Custom":
            d["function"] = self.spec.get("function")
        return d
