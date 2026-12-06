"""PTH vector fields, source normalization, embeddings, and ideal Euler rollout."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from pickle import UnpicklingError
from threading import Lock
from typing import TypedDict
import json
import numpy as np
import yaml
from scipy.io import loadmat
from sim.geometry import UnsafeSet, model_to_world, world_to_model

ROOT = Path(__file__).resolve().parents[1]
_CHECKPOINT_LOAD_LOCK = Lock()


def input_path(path):
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def model_catalog(path="configs/models.yaml"):
    with input_path(path).open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)["models"]


def load_torch_reference(path):
    """Read a legacy S2NNDS module using PyTorch's restricted unpickler."""
    import torch
    from vendor.S2NNDS import NNModels

    network_classes = (NNModels.DyanmicsNet, NNModels.BarrierNet, NNModels.LyapunovNet)
    adapter_classes = (*network_classes, NNModels.SineActivation)
    layers = (torch.nn.ModuleList, torch.nn.Linear, torch.nn.Tanh, torch.nn.ReLU,
              torch.nn.ELU, torch.nn.Softplus)
    # Historical checkpoints recorded the adapter as the top-level NNModels module.
    aliases = [(cls, f"NNModels.{cls.__name__}") for cls in adapter_classes]
    with _CHECKPOINT_LOAD_LOCK, torch.serialization.safe_globals([*adapter_classes, *aliases, *layers]):
        try:
            model = torch.load(path, map_location="cpu", weights_only=True)
        except (UnpicklingError, RuntimeError) as exc:
            raise ValueError(f"Cannot load S2NNDS checkpoint {path}: {exc}") from exc
    if not isinstance(model, network_classes):
        raise ValueError(f"Expected an S2NNDS network in checkpoint {path}")
    model.eval()
    return model


class PthMLP:
    """Evaluate checkpoint weights with the source float64 NumPy operations."""

    def __init__(self, path: str):
        import torch.nn as nn

        m = load_torch_reference(path)
        acts = {nn.Tanh: "Tanh", nn.ReLU: "Relu"}
        act = acts.get(type(m.sigmoid_f))
        if act is None and type(m.sigmoid_f).__name__ != "ELU":
            raise ValueError(f"Activation {type(m.sigmoid_f).__name__} is not supported")
        self.path = path
        self.dim = m.layers_f[0].in_features
        self.ops = []
        for i, layer in enumerate(m.layers_f):
            if layer.bias is not None:
                raise ValueError("Unexpected bias in checkpoint layer")
            # NumPy uses row vectors; checkpoints store weights for column vectors.
            self.ops.append(("matmul", layer.weight.detach().double().numpy().T))
            if i < len(m.layers_f) - 1:
                self.ops.append(("elu", 1.0) if act is None else ("act", act))
            else:
                # Output Tanh is fixed, regardless of the hidden-layer activation.
                self.ops.append(("act", "Tanh"))

    def __call__(self, x: np.ndarray) -> np.ndarray:
        y = np.asarray(x, dtype=np.float64)
        for typ, p in self.ops:
            if typ == "matmul":
                y = y @ p
            elif typ == "elu":
                y = np.where(y > 0, y, p * (np.exp(np.minimum(y, 0.0)) - 1.0))
            else:
                y = _ACT[p](y)
        return y


_ACT = {
    "Tanh": np.tanh,
    "Relu": lambda x: np.maximum(x, 0.0),
}


class LearnedDS:
    """Learned vector field in normalized task coordinates."""

    def __init__(self, shape, dataset, checkpoint):
        self.shape, self.dataset, self.source = shape, dataset, "pth"
        self.f = PthMLP(str(checkpoint))

    def f_n(self, x_n: np.ndarray) -> np.ndarray:
        return self.f(np.asarray(x_n, float).reshape(1, -1))[0]


@dataclass(frozen=True)
class LasaScaling:
    shape: str
    ps_mm: float
    vs_mm_s: float
    x0_n: np.ndarray
    demos_n: list[np.ndarray] = field(repr=False)
    dt_demo: float = 0.0


def lasa_scaling(shape: str, demo_path) -> LasaScaling:
    from pyLasaDataset.dataset import _Data

    ds = _Data(loadmat(demo_path), shape)
    P = np.concatenate([d.pos for d in ds.demos], axis=1)
    V = np.concatenate([d.vel for d in ds.demos], axis=1)
    ends = np.array([d.pos[:, -1] for d in ds.demos])
    if np.max(np.abs(ends)) > 1e-09:
        raise ValueError(
            f"{shape}: demonstration endpoints are not at the origin; check normalization"
        )
    ps = float(np.max(np.abs(P)))
    vs = float(np.max(np.abs(V)))
    x0 = np.mean([d.pos[:, 0] for d in ds.demos], axis=0) / ps
    return LasaScaling(shape, ps, vs, x0, [d.pos.T / ps for d in ds.demos], float(ds.dt))


def demo_files(package):
    """Match the 2D source loader's filename order for both reading and hashing."""
    demos = package["demos"]
    return sorted(demos, key=lambda path: Path(path).name) if package["dataset"] == "2D_Shapes" else demos


def shape_scaling(dataset: str, name: str, package) -> LasaScaling:
    if dataset == "LASA":
        return lasa_scaling(package["demo_name"], input_path(package["demos"][0]))
    cfg = json.loads(input_path(package["metadata"]).read_text())
    pos, vel = ([], [])
    if dataset == "2D_Shapes":
        import pandas as pd

        sub = cfg["hyperparameters"].get("subsample", 10)
        for demo in demo_files(package):
            df = pd.read_csv(input_path(demo))
            p = np.vstack([df.x, df.y])[:, ::sub]
            v = np.vstack([df.dx, df.dy])[:, ::sub]
            pos.append(p - p[:, -1:])
            vel.append(v)
        dt = 0.01
    elif dataset == "3D_Shapes":
        mat = loadmat(input_path(package["demos"][0]))
        for traj in np.squeeze(mat["data"]):
            p, v = (traj[:3, :], traj[3:, :])
            pos.append(p - p[:, -1:])
            vel.append(v)
        dt = 0.01
    else:
        raise ValueError(dataset)
    P = np.concatenate(pos, axis=1)
    V = np.concatenate(vel, axis=1)
    ps = float(np.max(np.abs(P)))
    vs = float(np.max(np.abs(V)))
    x0 = np.mean([p[:, 0] for p in pos], axis=0) / ps
    return LasaScaling(name, ps, vs, x0, [p.T / ps for p in pos], dt)


@dataclass
class PlanarEmbedding:
    """p = origin + L * [e1 e2] (x_n - anchor_n)."""

    origin: np.ndarray
    e1: np.ndarray
    e2: np.ndarray
    L: float
    anchor_n: np.ndarray

    def __post_init__(self):
        self.L = _embedding_scale(self.L)
        self.origin = _embedding_vector(self.origin, 3, "origin")
        e1 = _embedding_vector(self.e1, 3, "plane.e1")
        e2 = _embedding_vector(self.e2, 3, "plane.e2")
        e1_length = np.linalg.norm(e1)
        if e1_length == 0 or not np.isfinite(e1_length):
            raise ValueError("Embedding plane.e1 must have a finite, nonzero length")
        self.e1 = e1 / e1_length
        # Orthonormal axes keep L as the only spatial scale.
        perpendicular = e2 - e2 @ self.e1 * self.e1
        perpendicular_length = np.linalg.norm(perpendicular)
        if not np.isfinite(perpendicular_length) or perpendicular_length <= np.finfo(float).eps * np.linalg.norm(e2):
            raise ValueError("Embedding plane axes must be linearly independent")
        self.e2 = perpendicular / perpendicular_length
        self.normal = np.cross(self.e1, self.e2)
        self.anchor_n = _embedding_vector(self.anchor_n, 2, "anchor")
        self.E = np.stack([self.e1, self.e2], axis=1)

    def to_world(self, x_n: np.ndarray) -> np.ndarray:
        x_n = np.asarray(x_n, float)
        return self.origin + self.L * ((x_n - self.anchor_n) @ self.E.T)

    def world_to_model_with_offset(self, p: np.ndarray):
        """Project world points to normalized coordinates and return signed plane offsets in metres."""
        d = np.asarray(p, float) - self.origin
        x_n = d @ self.E / self.L + self.anchor_n
        return (x_n, d @ self.normal)

    def rotate_velocity_to_world(self, v2: np.ndarray) -> np.ndarray:
        """Rotate planar velocity components into world axes without multiplying by L."""
        return np.asarray(v2, float) @ self.E.T

    to_plane = world_to_model_with_offset
    vel_to_world = rotate_velocity_to_world


class SpatialEmbedding:
    """p = origin + L * A (x_n - anchor_n), A orthonormal (3x3)."""

    def __init__(self, origin, axes, L: float, anchor_n):
        A = np.asarray(axes, float)
        if A.shape != (3, 3):
            raise ValueError(f"spatial axes must be 3x3, got {A.shape}")
        if not np.allclose(A.T @ A, np.eye(3), atol=1e-09):
            raise ValueError("spatial axes must be orthonormal (distances are scaled by L only)")
        self.origin = _embedding_vector(origin, 3, "origin")
        self.E = A
        self.L = _embedding_scale(L)
        self.anchor_n = _embedding_vector(anchor_n, 3, "anchor")
        self.normal = np.zeros(3)

    def to_world(self, x_n):
        return self.origin + self.L * ((np.asarray(x_n, float) - self.anchor_n) @ self.E.T)

    def world_to_model_with_offset(self, p):
        """Invert the spatial embedding and return a zero plane offset."""
        d = np.asarray(p, float) - self.origin
        return (d @ self.E / self.L + self.anchor_n, 0.0)

    def rotate_velocity_to_world(self, v_n):
        """Rotate velocity components into world axes without multiplying by L."""
        return np.asarray(v_n, float) @ self.E.T

    to_plane = world_to_model_with_offset
    vel_to_world = rotate_velocity_to_world


def _embedding_scale(value) -> float:
    scale = float(value)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Embedding L must be finite and positive")
    return scale


def _embedding_vector(value, dimension: int, name: str) -> np.ndarray:
    vector = np.asarray(value, float)
    if vector.size != dimension or not np.isfinite(vector).all():
        raise ValueError(f"Embedding {name} must contain {dimension} finite coordinates")
    return vector.reshape(dimension)


def make_embedding(dim: int, center, L: float, plane=None, axes=None, anchor=None):
    """dim 2 -> PlanarEmbedding(center, e1, e2, L, anchor); dim 3 -> SpatialEmbedding."""
    anchor = np.zeros(dim) if anchor is None else np.asarray(anchor, float)
    if len(anchor) != dim:
        raise ValueError(f"anchor has {len(anchor)} entries, model dimension is {dim}")
    if dim == 2:
        return PlanarEmbedding(
            np.asarray(center, float), plane["e1"], plane["e2"], float(L), anchor
        )
    if dim == 3:
        return SpatialEmbedding(center, np.eye(3) if axes is None else axes, L, anchor)
    raise ValueError(f"no world embedding for {dim}D models")


def check_dims(ds, emb, x0_n) -> int:
    """Model input dimension == embedding dimension == len(x0_n); returns it."""
    d_model = int(ds.f.dim)
    d_emb = int(np.asarray(emb.E).shape[1])
    if not d_model == d_emb == len(x0_n):
        raise ValueError(
            f"dimension mismatch: model input {d_model}, embedding {d_emb}, x0 {len(x0_n)}"
        )
    return d_model


def ideal_rollout(ds, x0_n, dt: float, n_steps: int) -> np.ndarray:
    """Integrate the ideal DS with explicit Euler and return (n_steps + 1, dim)."""
    x0_n = np.asarray(x0_n, float)
    X = np.empty((n_steps + 1, len(x0_n)))
    X[0] = x0_n
    for k in range(n_steps):
        X[k + 1] = X[k] + dt * ds.f_n(X[k])
    return X


def restart_ideal(ds, embedding, point, dt, n_steps):
    """Restart the ideal DS from the model coordinates of the measured TCP."""
    x0 = world_to_model(np.asarray(point)[None], embedding)[0]
    return model_to_world(ideal_rollout(ds, x0, dt, n_steps), embedding), x0


SPATIAL_DEFAULT = {
    "center": [0.50, 0.0, 0.50],
    "L_m": 0.10,
    "axes": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
    "anchor": [0.0, 0.0, 0.0],
}
MULTISTART_DEFAULT = {"seed": 0, "n_starts": 20}


def sample_starts(box, seed, n_starts):
    """Draw the source uniform start set; prefixes are stable when the count changes."""
    box = np.asarray(box, float)
    return np.random.default_rng(int(seed)).uniform(
        box[:, 0], box[:, 1], size=(int(n_starts), len(box))
    )


class Scenario(TypedDict):
    package: dict
    ds: LearnedDS
    sc: LasaScaling
    dim: int
    x0: np.ndarray
    start_label: str
    emb: PlanarEmbedding | SpatialEmbedding
    unsafe: UnsafeSet | None
    unsafe_info: dict[str, object]
    obstacle_level: Callable[[np.ndarray], np.ndarray] | None
    s2nnds_config: str | None
    domain: np.ndarray | None
    init_box: np.ndarray | None
    warnings: list[str]
    dataset: str
    shape: str


def load_scenario(cfg: dict) -> Scenario:
    package = model_catalog(cfg["model_catalog"])[cfg["model"]]
    if not package["selectable"]:
        raise ValueError(package["reason"])
    dataset, shape = package["dataset"], package["shape"]
    if cfg.get("model_source", "pth") != "pth":
        raise ValueError("only the verified model_f.pth is supported (model_source: pth)")
    ds = LearnedDS(shape, dataset, input_path(package["checkpoint"]))
    dim = int(ds.f.dim)
    sc = shape_scaling(dataset, shape, package)
    if dim != len(sc.x0_n):
        raise ValueError(f"{dataset}/{shape}: model dim {dim} != demonstration dim {len(sc.x0_n)}")
    if dim not in (2, 3):
        raise ValueError(f"{dim}D models are not supported")
    s2_path = str(input_path(package["metadata"]))
    s2 = json.loads(Path(s2_path).read_text())
    warnings = []
    t = cfg["task"]
    start = t.get("start", "demo_mean")
    box = None
    if s2 is not None and s2.get("plotting", {}).get("init_range"):
        box = np.asarray(s2["plotting"]["init_range"], float)
    if start == "demo_mean":
        x0, label = (np.asarray(sc.x0_n, float), "demo_mean")
    elif isinstance(start, dict) and "x0" in start:
        x0, label = (np.asarray(start["x0"], float), "x0")
        if len(x0) != dim:
            raise ValueError(f"task.start.x0 needs {dim} values")
    elif isinstance(start, dict) and "index" in start:
        if box is None:
            raise ValueError(
                f"no init_range for {dataset}/{shape} in {s2_path}; cannot draw a verified start set"
            )
        ms = {**MULTISTART_DEFAULT, **(cfg.get("multistart") or {})}
        X0 = sample_starts(box, ms["seed"], ms["n_starts"])
        i = int(start["index"])
        if not 0 <= i < len(X0):
            raise ValueError(f"task.start.index must be in 0..{len(X0) - 1}")
        x0, label = (X0[i], f"start{i}")
    else:
        raise ValueError(f"unknown task.start {start!r}")
    dom = None
    if s2 is not None:
        dom = np.asarray(s2["domain"]["range"], float)
        if np.any(x0 < dom[:, 0]) or np.any(x0 > dom[:, 1]):
            warnings.append("x0 is outside the S2NNDS training domain")
    if box is not None and (np.any(x0 < box[:, 0]) or np.any(x0 > box[:, 1])):
        warnings.append("x0 is outside the verified initial set (no convergence guarantee)")
    if dim == 2:
        emb = make_embedding(2, t["center"], float(t["L_m"]), plane=t["plane"], anchor=t["anchor"])
    else:
        spatial = cfg.get("spatial") or {}
        unknown = set(spatial) - set(SPATIAL_DEFAULT)
        if unknown:
            raise ValueError(f"unknown spatial keys {sorted(unknown)}")
        sp3 = {**SPATIAL_DEFAULT, **{k: t[k] for k in ("center", "L_m") if k in t}, **spatial}
        emb = make_embedding(
            3, sp3["center"], float(sp3["L_m"]), axes=sp3["axes"], anchor=sp3["anchor"]
        )
    unsafe = UnsafeSet(s2.get("unsafe") if s2 else None, dim)
    if not unsafe.supported:
        warnings.append(f"unsafe-set clearance disabled: {unsafe.reason}")
    return {
        "package": package,
        "ds": ds,
        "sc": sc,
        "dim": dim,
        "x0": x0,
        "start_label": label,
        "emb": emb,
        "unsafe": unsafe if unsafe.supported else None,
        "unsafe_info": unsafe.describe(),
        "obstacle_level": unsafe.level_set,
        "s2nnds_config": s2_path if s2 is not None else None,
        "domain": dom,
        "init_box": box,
        "warnings": warnings,
        "dataset": dataset,
        "shape": shape,
    }
