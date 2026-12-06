"""Saved-run validation and interrupted output through the run interfaces."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from evaluation.aggregate import aggregate, observed_torque_peak, summarize_run
from evaluation.barrier import path_events
from evaluation.plots import experiment_setting, select_batch_runs
from evaluation.run_artifacts import read_config, read_trajectory, sha256, write_csv, write_json, write_trajectory
from experiment import run_single


class RunArtifactTests(unittest.TestCase):
    def test_interrupted_table_update_preserves_previous_table(self):
        def interrupted_rows():
            yield {"status": "running"}
            raise OSError("write interrupted")

        with TemporaryDirectory() as temporary:
            table = Path(temporary) / "runs.csv"
            write_csv(table, ["status"], [{"status": "planned"}])
            with self.assertRaisesRegex(OSError, "write interrupted"):
                write_csv(table, ["status"], interrupted_rows())
            self.assertEqual(table.read_text(encoding="utf-8"), "status\nplanned\n")
            self.assertEqual(list(table.parent.iterdir()), [table])

    def test_diagnostics_verify_the_saved_trajectory(self):
        with TemporaryDirectory() as temporary:
            run = Path(temporary)
            trajectory = {"t": np.array([0.0, 0.1, 0.2]), "tau_applied": np.array([[4.0], [5.0]])}
            write_trajectory(run, trajectory)
            manifest = {"config": {"controller": "pic"}, "trajectory_sha256": sha256(run / "traj.npz")}
            write_json(run / "manifest.json", manifest)
            self.assertEqual(read_config(run, manifest), {"controller": "pic"})
            np.testing.assert_array_equal(read_trajectory(run, manifest)["tau_applied"], [[4.0], [5.0]])
            self.assertEqual(observed_torque_peak(run), 5.0)
            write_trajectory(run, {**trajectory, "tau_applied": np.array([[40.0], [50.0]])})
            self.assertIsNone(observed_torque_peak(run))
            with self.assertRaisesRegex(ValueError, "trajectory hash"):
                read_trajectory(run, manifest)

    def test_bad_saved_yaml_is_reported_for_the_run(self):
        with TemporaryDirectory() as temporary:
            run = Path(temporary)
            config = run / "config_resolved.yaml"
            config.write_text("sim: [\n", encoding="utf-8")
            write_trajectory(run, {"t": np.array([0.0, 0.1])})
            write_json(run / "manifest.json", {
                "status": "complete", "evaluation_schema": 2,
                "artifact_sha256": {name: sha256(run / name) for name in (config.name, "traj.npz")},
            })
            result = summarize_run("start_000", run, {}, recompute=True)
            self.assertEqual(result["metrics_status"], "invalid")
            self.assertIn("Cannot evaluate saved run", result["notes"])

    def test_failed_setup_keeps_a_manifest_and_traceback(self):
        with TemporaryDirectory() as temporary:
            run = Path(temporary) / "start_000"
            self.assertEqual(run_single({"controller": "servo"}, run, hashes={}), 1)
            manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["status"], "error")
            self.assertEqual(manifest["failure_stage"], "run_setup")
            self.assertIn("KeyError", (run / "error.txt").read_text(encoding="utf-8"))

    def test_summary_uses_the_archived_acceleration_reference(self):
        with TemporaryDirectory() as temporary:
            run = Path(temporary)
            write_trajectory(run, {"t": np.array([0.0, 0.1]), "qacc": np.array([[9.0]])})
            write_json(run / "metrics.json", {"finite": True})
            write_json(run / "manifest.json", {
                "status": "complete", "robot": "FR3", "robot_model": {"acceleration_reference_rad_s2": 8.0},
                "artifact_sha256": {"traj.npz": sha256(run / "traj.npz")},
            })
            aggregate(run)
            summary = (run / "summary.md").read_text(encoding="utf-8")
            self.assertIn("Saved acceleration reference exceeded in simulation | 1 | 1 | 0 |", summary)

    def test_batch_plot_selection_preserves_member_identity_and_unknown_events(self):
        with TemporaryDirectory() as temporary:
            batch = Path(temporary)
            absolute = batch / "outlier"
            write_csv(batch / "runs.csv", ["start_id", "member", "run_dir", "domain_exit"], [
                {"start_id": "s0", "member": "free", "run_dir": "s0/free", "domain_exit": True},
                {"start_id": "s0", "member": "locked", "run_dir": "s0/locked", "domain_exit": False},
                {"start_id": "s1", "member": "free", "run_dir": str(absolute), "domain_exit": None},
            ])
            self.assertEqual(select_batch_runs(batch, event="domain_exit"), [("s0/free", batch / "s0/free")])
            self.assertEqual(select_batch_runs(batch, start_ids=["s1"], member="free"), [("s1/free", absolute)])
            with self.assertRaisesRegex(ValueError, "evaluated: 1/1"):
                select_batch_runs(batch, event="domain_exit", member="locked")

    def test_plot_labels_support_default_plant_and_archived_disturbances(self):
        self.assertEqual(experiment_setting({}), "Nominal")
        self.assertEqual(experiment_setting({"plant": {"gravity_scale": 0.9}}), "Configured")
        self.assertEqual(experiment_setting({}, {"disturbance": {"enabled": True}}), "Configured")

    def test_barrier_events_distinguish_zero_closed_box_and_outside_samples(self):
        event = path_events(
            np.array([0.0, 0.1, 0.2, 0.3]),
            np.array([[0.5, 0.5], [1.0, 0.5], [1.2, 0.5], [0.7, 0.7]]),
            np.array([0.0, 0.2, 0.9, -0.1]),
            np.array([[0.0, 1.0], [0.0, 1.0]]),
        )
        self.assertEqual(event["positive_samples_inside"], 1)
        self.assertEqual(event["first_positive_inside_s"], 0.1)
        self.assertEqual(event["box_exit_samples"], 1)
        self.assertEqual(event["first_box_exit_s"], 0.2)
