"""Plan reproducible starts, call the single-run writer, and aggregate every attempt."""

from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from itertools import groupby
from operator import itemgetter
from pathlib import Path
import re
import sys
import traceback

import numpy as np
import yaml

from evaluation.aggregate import aggregate
from evaluation.run_artifacts import write_csv, write_json, write_text
from sim.ds import MULTISTART_DEFAULT, load_scenario, sample_starts
from sim.pairs import comparison_configs, pairing_settings, plan_pair
from sim.sim import sim_params
from sim.starts import initialization_settings

START_FIELDS = (
    "start_id",
    "run_dir",
    "start_index",
    "model",
    "start_seed",
    "ik_seed",
    "x0_n",
    "tcp_start_m",
    "q_start_rad",
    "status",
    "error",
    "robot",
    "member",
    "pair_id",
    "initialization_status",
    "initialization_mode",
    "position_error_m",
    "x0_margin_m",
)


def read_starts(path, *, start_id=None, member=None):
    rows = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(rows, list):
        raise ValueError("starts.json must contain a list")
    selected = []
    seen = set()
    for row in rows:
        identity = row["start_id"]
        if start_id is not None and identity != start_id or member is not None and row.get("member") != member:
            continue
        if not re.fullmatch(r"[A-Za-z0-9_-]+", identity):
            raise ValueError(f"Invalid start_id: {identity!r}")
        if identity in seen:
            raise ValueError(f"Ambiguous start_id {identity!r}. Select a pair member with --member")
        seen.add(identity)
        selected.append(row)
    if not selected:
        raise ValueError("No matching saved start")
    return selected


def start_config(cfg, count, index):
    """Replace the nominal single start with indexed sampling and the existing start IK."""
    child = deepcopy(cfg)
    child.pop("pairing", None)
    # This count controls sampled TCP targets; sim.n_starts controls IK candidates.
    child["multistart"] = {**MULTISTART_DEFAULT, **(cfg.get("multistart") or {}), "n_starts": count}
    child["task"]["start"] = {"index": index}
    child["task"]["q_start_rad"] = None
    return child


def plan_starts(cfg, count):
    """Use exactly the loader's sampling and embedding; controller choice is irrelevant."""
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise ValueError("runs must be a positive integer")
    child = start_config(cfg, count, 0)
    scenario = load_scenario(child)
    box = scenario["init_box"]
    if box is None:
        raise ValueError("Batch execution requires plotting.init_range in the model metadata")
    box = np.asarray(box, float)
    if (
        box.shape != (scenario["dim"], 2)
        or not np.isfinite(box).all()
        or np.any(box[:, 0] > box[:, 1])
    ):
        raise ValueError(
            "plotting.init_range must contain finite ordered bounds for every model axis"
        )
    seed = child["multistart"]["seed"]
    ik_seed = sim_params(cfg).seed
    X0 = sample_starts(box, seed, count)
    P0 = scenario["emb"].to_world(X0)
    P0 = P0 + float(child["task"].get("out_of_plane_offset_m", 0)) * scenario["emb"].normal
    return [
        {
            "start_id": f"start_{i:03d}",
            "run_dir": f"start_{i:03d}",
            "start_index": i,
            "model": cfg["model"],
            "start_seed": seed,
            "ik_seed": ik_seed,
            "x0_n": x.tolist(),
            "tcp_start_m": p.tolist(),
            "q_start_rad": None,
            "status": "planned",
            "error": None,
        }
        for i, (x, p) in enumerate(zip(X0, P0))
    ]


def refresh_start(output, row):
    path = output / row["run_dir"] / "manifest.json"
    if not path.is_file():
        row["status"] = "missing"
        return
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
        row["status"] = saved["status"]
        row["q_start_rad"] = saved.get("q_start_rad")
        row["error"] = saved.get("error")
        row["initialization_status"] = saved.get("initialization_status")
        row["initialization_mode"] = saved.get("initialization_mode", row.get("initialization_mode"))
        for key in ("position_error_m", "x0_margin_m"):
            row[key] = saved.get(key)
        row["ik_seed"] = saved.get("seeds", {}).get("ik", row["ik_seed"])
        for key in ("pair_id", "member"):
            row[key] = saved.get(key, row.get(key))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        row.update(status="invalid_manifest", error=str(exc))


def record_setup_error(output, row, cfg, exc):
    directory = output / row["run_dir"]
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "manifest.json"
    manifest = {key: row[key] for key in ("model", "robot", "start_id", "member", "pair_id")}
    if path.is_file():
        try:
            saved = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            saved = None
        if isinstance(saved, dict):
            if saved.get("status") not in (None, "incomplete"):
                return
            manifest.update(saved)
    manifest.update(status="error", controller=cfg["controller"], failure_stage="run_setup",
                    error=f"{type(exc).__name__}: {exc}")
    write_json(path, manifest)
    write_text(directory / "error.txt", traceback.format_exc())


def run_batch(cfg, output, count, run_single, *, hashes, command_line, saved_rows=None, hash_inputs=None):
    """Keep failed and unattempted starts in the plan. Robot pairs require hash_inputs."""
    comparison = lock = posture = None
    configs = {None: cfg}
    pairing = cfg.get("pairing")
    if pairing is not None:
        if saved_rows is not None:
            raise ValueError("pairing requires a fresh batch")
        comparison, lock, posture = pairing_settings(pairing)
        configs = comparison_configs(cfg, comparison, lock)
    if saved_rows is None:
        targets = plan_starts(cfg, count)
    else:
        if count > len(saved_rows):
            raise ValueError("Requested more runs than available saved starts")
        targets = [
            {"start_index": i, "start_id": r["start_id"], "run_dir": r["start_id"],
             "model": cfg["model"], "start_seed": r.get("start_seed"), "ik_seed": r["ik_seed"],
             "x0_n": r["x0_n"], "tcp_start_m": r["tcp_start_m"], "status": "planned",
             "q_start_rad": None, "error": None}
            for i, r in enumerate(saved_rows[:count])
        ]
    rows = [{**target, "robot": variant["robot"], "member": member,
             "pair_id": f"{comparison}_{target['start_id']}" if member else None,
             "initialization_mode": (variant.get("initialization") or {}).get("mode"),
             "run_dir": f"{target['start_id']}/{member}" if member else target["start_id"]}
            for target in targets for member, variant in configs.items()]
    robot_hashes = {cfg["robot"]: hashes}
    for variant in configs.values():
        if variant["robot"] not in robot_hashes:
            if hash_inputs is None:
                raise ValueError("A batch with multiple robots requires hash_inputs")
            robot_hashes[variant["robot"]] = hash_inputs(variant)
    output = Path(output)
    try:
        output.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        print(f"Output directory already exists: {output}", file=sys.stderr)
        return 2
    starts = output / "starts.csv"
    # Persist the full plan first so interrupted batches retain unattempted starts.
    write_csv(starts, START_FIELDS, rows)
    write_text(output / "batch_config.yaml", yaml.safe_dump(cfg, sort_keys=False))
    uses_start_ik = saved_rows is None and any(initialization_settings(c) is None for c in configs.values())
    simulation = sim_params(cfg)
    report = {
        "status": "incomplete",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "model": cfg["model"],
        "robot": cfg["robot"],
        "controller": cfg["controller"],
        "planned_runs": len(rows),
        "command_line": list(command_line),
        "input_sha256": hashes,
        "sampling": "saved starts.json" if saved_rows is not None else "uniform plotting.init_range; source NumPy default_rng",
        "start_seed": rows[0]["start_seed"],
        "ik_seed": simulation.seed if uses_start_ik else None,
        "ik_n_starts": simulation.n_starts if uses_start_ik else 0,
    }
    if comparison:
        report.update(comparison=comparison, sigma_gap=posture["min_sigma_gap"] if posture else None,
                      lock=lock)
    write_json(output / "batch.json", report)
    completed = False
    exit_code = 0
    try:
        for index, group in groupby(rows, key=itemgetter("start_index")):
            group = list(group)
            variants = {member: start_config(c, count, index) for member, c in configs.items()}
            start_id = group[0]["start_id"]
            print(f"Batch start {index + 1}/{count}: {start_id}", flush=True)
            try:
                pair = plan_pair(variants, start_id, comparison, posture) if comparison else {}
            except Exception as exc:
                for row in group:
                    record_setup_error(output, row, cfg, exc)
                exit_code = 1
                continue
            for row in group:
                member = row["member"]
                child = variants[member]
                replay = {}
                if member in pair:
                    replay["start_row"] = {**pair[member], "start_seed": row["start_seed"]}
                elif comparison:
                    replay["pair_member"] = {key: row[key] for key in ("member", "pair_id")}
                elif saved_rows is not None:
                    replay["start_row"] = saved_rows[index]
                try:
                    code = run_single(child, output / row["run_dir"], hashes=robot_hashes[child["robot"]],
                                      command_line=command_line, start_id=start_id, **replay)
                except Exception as exc:
                    record_setup_error(output, row, cfg, exc)
                    code = 1
                refresh_start(output, row)
                write_csv(starts, START_FIELDS, rows)
                if code != 0 or row["status"] != "complete":
                    exit_code = 1
        completed = True
    finally:
        # Also runs after Ctrl-C: untouched plan entries become explicit missing rows.
        for row in rows:
            refresh_start(output, row)
        write_csv(starts, START_FIELDS, rows)
        csv_path, table, _ = aggregate(output)
        report.update(
            status="complete" if completed else "incomplete",
            complete_runs=sum(row["status"] == "complete" for row in table),
            other_runs=sum(row["status"] != "complete" for row in table),
            starts_sha256=hashlib.sha256(starts.read_bytes()).hexdigest(),
        )
        records = []
        for row in rows:
            path = output / row["run_dir"] / "starts.json"
            if path.is_file():
                records.extend(json.loads(path.read_text(encoding="utf-8")))
        if records:
            write_json(output / "starts.json", records)
        if comparison:
            valid = {member: {r["start_id"] for r in records if r["member"] == member
                              and r["status"] == "valid"} for member in configs}
            report["valid_start_ids"] = {k: sorted(ids) for k, ids in valid.items()}
            report["common_valid_start_ids"] = sorted(set.intersection(*valid.values()))
            report["valid_start_counts"] = {member: len(ids) for member, ids in valid.items()}
            report["common_valid_pairs"] = len(report["common_valid_start_ids"])
            print(f"Valid starts {report['valid_start_counts']}, common pairs {report['common_valid_pairs']}")
        write_json(output / "batch.json", report)
        print(f"Saved batch table: {csv_path.resolve()} ({len(table)} planned starts)", flush=True)
    return exit_code
