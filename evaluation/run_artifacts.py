"""Read and write the files that describe a saved simulation run."""

from contextlib import contextmanager
from dataclasses import asdict, is_dataclass
import csv
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import yaml


def jsonable(value):
    if is_dataclass(value):
        return jsonable(asdict(value))
    if isinstance(value, dict):
        return {k: jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def sha256(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


@contextmanager
def _atomic_open(path, mode, **kwargs):
    path = Path(path)
    temporary = NamedTemporaryFile(mode, dir=path.parent, prefix=f".{path.name}.", delete=False, **kwargs)
    temporary_path = Path(temporary.name)
    try:
        with temporary:
            yield temporary
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def write_text(path, text):
    with _atomic_open(path, "w", encoding="utf-8") as handle:
        handle.write(text)


def write_json(path, value):
    write_text(path, json.dumps(jsonable(value), indent=2, allow_nan=False) + "\n")


def write_csv(path, fields, rows):
    def cell(value):
        if value is None:
            return "NA"
        return json.dumps(value) if isinstance(value, (list, bool)) else value

    with _atomic_open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: cell(value) for key, value in row.items()} for row in rows)


def write_trajectory(directory, trajectory):
    with _atomic_open(Path(directory) / "traj.npz", "wb") as handle:
        np.savez_compressed(handle, **trajectory)


def read_object(path, notes):
    """Keep missing or malformed artifacts visible instead of skipping their run."""
    if not path.is_file():
        notes.append(f"Missing {path.name}")
        return {}, "missing"
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(value, dict):
            raise ValueError("expected a JSON object")
        return value, "available"
    except (OSError, ValueError) as exc:
        notes.append(f"Invalid {path.name}: {exc}")
        return {}, "invalid"


def read_config(directory, manifest):
    """Use the resolved YAML, or the embedded configuration of an old TCP run."""
    path = Path(directory) / "config_resolved.yaml"
    expected = manifest.get("artifact_sha256", {}).get(path.name)
    if expected is not None or "config" not in manifest:
        contents = path.read_bytes()
        if expected is not None and hashlib.sha256(contents).hexdigest() != expected:
            raise ValueError("Saved effective configuration hash does not match the run")
        return yaml.safe_load(contents.decode("utf-8"))
    return manifest["config"]


@contextmanager
def open_trajectory(directory, manifest, *, allow_unhashed=False):
    """Read selected arrays from the same file that was checked against the manifest."""
    path = Path(directory) / "traj.npz"
    expected = manifest.get("artifact_sha256", {}).get(path.name, manifest.get("trajectory_sha256"))
    has_archive_schema = "artifact_sha256" in manifest or "evaluation_schema" in manifest
    if expected is None and (not allow_unhashed or has_archive_schema):
        raise ValueError("Missing or mismatched trajectory hash")
    with path.open("rb") as handle:
        if expected is not None and hashlib.file_digest(handle, "sha256").hexdigest() != expected:
            raise ValueError("Missing or mismatched trajectory hash")
        handle.seek(0)
        with np.load(handle, allow_pickle=False) as arrays:
            yield arrays


def read_trajectory(directory, manifest):
    with open_trajectory(directory, manifest) as arrays:
        return {name: arrays[name] for name in arrays.files}
