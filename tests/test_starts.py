"""Reproducibility and task geometry at the same interfaces used by the CLI."""
import unittest
from copy import deepcopy
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import json
from unittest.mock import patch

import mujoco
import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from evaluation.aggregate import summarize_run
from evaluation.metrics import evaluate_saved_run, tracking_metrics
from experiment import load_config, run_single
from main import main
from sim.batch import start_config
from sim.controllers import Command, pic, servo
from sim.pairs import comparison_configs, plan_pair
from sim.sim import SimParams, build_case, execute_intervals, goal_stop, prepare_case
from sim.robot import (
    IKParams, ROBOTS, Robot, UR5E, apply_plant, gravity_artifact_path, load_gravity_artifact,
    Target, orientation_params, perp_basis, position_servo_map, scaled_sigma_min, solve_qdot,
    synthetic_frictionloss, task_rows,
)
from sim.starts import APPROACH_FAILED, NO_IK, NO_PAIR, OUTSIDE_X0, STATIC_UNHOLDABLE, StartProblem, StartUnavailable
from tools.generate_fr3_variants import MODEL_DIR, generated_models, matches_generated_xml
from tools.generate_gravity_artifacts import GRAVITY_MODELS


def assert_same_trajectory(expected, actual):
    with np.load(expected, allow_pickle=False) as left, np.load(actual, allow_pickle=False) as right:
        if set(left.files) != set(right.files):
            raise AssertionError(f"Trajectory fields differ: {set(left.files) ^ set(right.files)}")
        for field in left.files:
            np.testing.assert_array_equal(left[field], right[field], err_msg=field, strict=True)


class StartTests(unittest.TestCase):
    def test_fr3_variants_match_generated_assets(self):
        for name, generated in generated_models().items():
            with self.subTest(model=name):
                committed = (MODEL_DIR / name).read_text(encoding="utf-8")
                self.assertTrue(matches_generated_xml(committed, generated))
                changed = generated.replace('name="fr3_link4"', 'name="changed_link4"', 1)
                self.assertNotEqual(changed, generated)
                self.assertFalse(matches_generated_xml(changed, generated))

    def test_locking_the_base_preserves_home_self_contact_filter(self):
        for name in ("FR3", "FR3_fixed_J1", "FR3_fixed_J1_J3", "FR3_fixed_J1_J5"):
            with self.subTest(name=name):
                robot = Robot(ROBOTS[name])
                robot.data.qpos[robot.qadr] = robot.reference_posture()
                mujoco.mj_forward(robot.model, robot.data)
                self.assertEqual(robot.data.ncon, 0)

    def test_real_self_contact_survives_a_wrist_lock(self):
        q = np.array([2.702039, .171347, -1.193862, -1.277630, 1.003839, .440714, 2.898543])
        for name, angles in (("FR3", None), ("FR3_fixed_J7", {"fr3_joint7": q[-1]})):
            with self.subTest(name=name):
                robot = Robot(ROBOTS[name], fixed_joints_rad=angles)
                robot.data.qpos[robot.qadr] = q[:robot.n]
                mujoco.mj_forward(robot.model, robot.data)
                pairs = {tuple(sorted(robot.model.geom(g).name for g in contact.geom))
                         for contact in robot.data.contact}
                self.assertIn(("fr3_link5_collision", "fr3_link7_collision"), pairs)

    def test_servo_centers_free_roll_in_rank_deficient_axis5(self):
        cfg = load_config("configs/worm_pic.yaml", ["robot=FR3_fixed_J1_J3"])
        case = prepare_case(cfg)
        robot = case.robot
        q = robot.q_home
        _, R = robot.fk(q)
        rows = task_rows(robot.jac(), R, case.tgt, np.zeros(3), 1.0)[0]
        span = robot.q_max - robot.q_min
        mid = robot.q_min + span / 2
        qd, _ = solve_qdot(rows, np.zeros(5), np.ones(robot.n, bool), robot.qd_max,
                           IKParams(k_null=1.0), q, mid, span)
        spin = robot.spec.joints.index("fr3_joint7")
        self.assertAlmostEqual(qd[spin], (mid[spin] - q[spin]) / (span[spin] / 2))
        np.testing.assert_allclose(rows @ qd, 0, atol=1e-12)

    def test_singular_angular_inertia_at_a_locked_start(self):
        for name in ("FR3_fixed_J5", "FR3_fixed_J3_J5_J7"):
            cfg = load_config("configs/worm_pic.yaml", [f"robot={name}", "sim.n_starts=1"])
            robot = Robot(ROBOTS[name])
            q = robot.reference_posture()
            p, R = robot.fk(q)
            cfg["task"].update(orientation="hold", center=p.tolist(), start={"x0": [0, 0]},
                               R_des=R.tolist())
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "rotational inertia"):
                build_case(cfg)
            cfg["controller"] = "servo"
            with self.subTest(name=name, controller="servo"):
                np.testing.assert_array_equal(build_case(cfg).q_start, q)

    def test_pairing_is_selected_by_yaml(self):
        args = ["configs/worm_pic.yaml", "--set", "sim.n_starts=1", "--set", "sim.T_max=0.002",
                "--set", "pairing={mode: lock, fixed_joints_rad: {fr3_joint5: 0.2}}"]
        with TemporaryDirectory() as tmp:
            batch = Path(tmp) / "batch"
            self.assertEqual(main([*args, "--output", str(batch)]), 2)
            self.assertFalse(batch.exists())
            self.assertEqual(main([*args, "--runs", "1", "--output", str(batch)]), 0)
            rows = json.loads((batch / "starts.json").read_text())
            free, locked = rows
            self.assertEqual((free["member"], locked["member"]), ("free", "locked"))
            self.assertEqual(free["q_start_full_rad"], locked["q_start_full_rad"])
            self.assertEqual(free["q_start_full_rad"][4], 0.2)

    def test_batch_and_single_cli_replay_identical_trajectory(self):
        args = ["configs/worm_pic.yaml", "--set", "sim.n_starts=1", "--set", "sim.T_max=0.002"]
        with TemporaryDirectory() as tmp:
            batch, replay = Path(tmp) / "batch", Path(tmp) / "replay"
            self.assertEqual(main([*args, "--runs", "1", "--output", str(batch)]), 0)
            replay_yaml = Path(tmp) / "replay.yaml"
            cfg = load_config(batch / "batch_config.yaml")
            cfg["initialization"] = {"mode": "approach"}
            replay_yaml.write_text(yaml.safe_dump(cfg))
            with (patch("sim.starts.multistart_ik", side_effect=AssertionError("replay ran IK")),
                  patch.object(servo, "approach", side_effect=AssertionError("replay drove from home"))):
                self.assertEqual(main([str(replay_yaml), "--start-list", str(batch / "starts.json"),
                                       "--start-id", "start_000", "--output", str(replay)]), 0)
            with np.load(batch / "start_000/traj.npz") as a, np.load(replay / "traj.npz") as b:
                for field in ("Q", "QD", "P", "sigma_min_task"):
                    np.testing.assert_array_equal(a[field], b[field])

    def test_batch_from_legacy_yaml_uses_native_ds_velocity(self):
        cfg = load_config("configs/worm_pic.yaml")
        cfg["sim"].update(T_max=0.004, n_starts=1)
        cfg.update(time_rate="demo", ds_speed_factor=0.5)
        with TemporaryDirectory() as tmp:
            config, batch = (Path(tmp) / name for name in ("legacy.yaml", "batch"))
            config.write_text(yaml.safe_dump(cfg))
            self.assertEqual(main([str(config), "--runs", "1", "--output", str(batch)]), 0)
            resolved = yaml.safe_load((batch / "batch_config.yaml").read_text())
            self.assertNotIn("time_rate", resolved)
            self.assertNotIn("ds_speed_factor", resolved)
            run = batch / "start_000"
            row = json.loads((run / "starts.json").read_text())[0]
            case = build_case(load_config(run / "config_resolved.yaml"), start_row=row)
            with np.load(run / "traj.npz") as tr:
                x0 = tr["X_ideal"][0]
                np.testing.assert_array_equal(tr["X_ideal"][1], x0 + case.sp.dt * case.ds.f_n(x0))
                x, dp = case.emb.to_plane(tr["P"][0])
                f = case.emb.L * case.emb.vel_to_world(case.ds.f_n(x)) - case.sp.k_perp * dp * case.emb.normal
                self.assertEqual(tr["f_norm"][0], np.linalg.norm(f))

    def test_approach_handoff_and_replay_when_pose_ik_fails(self):
        cfg = load_config("configs/failure_analysis/worm_fr3_axis5.yaml")
        self.assertEqual(cfg["sim"]["T_max"], 20.0)
        self.assertTrue(cfg["failure_analysis"])
        self.assertNotIn("initialization", cfg)
        cfg["sim"]["T_max"] = 0.004
        cfg["pairing"] = {"mode": "initialization"}

        def no_pose_ik(problem):
            self.assertIsNone(problem.approach)
            raise StartUnavailable(problem.record(status=NO_IK))

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            config, batch, replay = root / "pilot.yaml", root / "batch", root / "replay"
            config.write_text(yaml.safe_dump(cfg))
            with patch.object(StartProblem, "solve", autospec=True, side_effect=no_pose_ik) as solve:
                self.assertEqual(main([str(config), "--runs", "1", "--output", str(batch)]), 1)
                self.assertEqual(solve.call_count, 1)
            approached, direct = json.loads((batch / "starts.json").read_text())
            self.assertEqual((approached["status"], direct["status"]), ("valid", NO_IK))
            self.assertEqual(approached["tcp_start_m"], direct["tcp_start_m"])
            self.assertEqual(approached["version"], 2)
            report = approached["initialization"]
            self.assertEqual(report["reason"], "settled")
            self.assertGreaterEqual(report["settled_s"], report["settings"]["settle_s"])
            last = report["last_state"]
            self.assertTrue(np.any(np.asarray(last["qd_rad_s"]) != 0.0))
            run = batch / "start_000/approach"
            cfg_path = run / "config_resolved.yaml"
            with (patch.object(StartProblem, "solve", side_effect=AssertionError("replay ran IK")),
                  patch.object(servo, "approach", side_effect=AssertionError("replay drove from home"))):
                self.assertEqual(main([str(cfg_path), "--start-list", str(batch / "starts.json"),
                                       "--start-id", "start_000", "--member", "approach",
                                       "--output", str(replay)]), 0)
            case = build_case(load_config(cfg_path), start_row=approached)
            with np.load(run / "traj.npz") as tr, np.load(replay / "traj.npz") as played:
                self.assertTrue(case.starts.in_initial_set(tr["Xn"][0]))
                np.testing.assert_array_equal(tr["t"], np.arange(5) * case.sp.dt)
                for key, field in (("Q", "q_rad"), ("QD", "qd_rad_s"), ("P", "tcp_m")):
                    np.testing.assert_array_equal(tr[key][0], last[field])
                for key in tr.files:
                    np.testing.assert_array_equal(tr[key], played[key])
                x0 = case.x0_n
                np.testing.assert_array_equal(tr["X_ideal"][1], x0 + case.sp.dt * case.ds.f_n(x0))
                x, dp = case.emb.to_plane(tr["P"][0])
                f = case.emb.L * case.emb.vel_to_world(case.ds.f_n(x)) - case.sp.k_perp * dp * case.emb.normal
                self.assertEqual(tr["f_norm"][0], np.linalg.norm(f))

    def test_approach_timeout_is_aggregated_and_direct_ik_can_run(self):
        cfg = load_config("configs/failure_analysis/worm_fr3_axis5.yaml")
        cfg["initialization"] = {"mode": "approach", "timeout_s": 0.002}
        cfg["sim"].update(T_max=0.004, n_starts=1)
        cfg["pairing"] = {"mode": "initialization"}
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            config, batch = root / "pilot.yaml", root / "batch"
            config.write_text(yaml.safe_dump(cfg))
            self.assertEqual(main([str(config), "--runs", "1", "--output", str(batch)]), 1)
            with (batch / "runs.csv").open() as handle:
                failed, direct = list(csv.DictReader(handle))
            self.assertEqual((failed["initialization_status"], failed["approach_reason"]), (APPROACH_FAILED, "timeout"))
            self.assertEqual(failed["goal_failure"], "NA")
            self.assertEqual(direct["status"], "complete")
            run = batch / "start_000/approach"
            self.assertFalse((run / "traj.npz").exists())
            row = json.loads((run / "starts.json").read_text())[0]
            self.assertIsNone(row["q_start_rad"])
            self.assertEqual(row["initialization"]["duration_s"], 0.002)
            self.assertIsNotNone(row["initialization"]["last_state"]["q_rad"])

    def test_edge_handoff_is_inside_x0_and_outside_state_is_rejected(self):
        cfg = load_config("configs/failure_analysis/worm_fr3_axis5.yaml")
        box = build_case(cfg).scenario["init_box"]
        cfg["task"]["start"] = {"x0": [float(box[0, 1] - 0.001), float(box[1].mean())]}
        case = build_case(cfg)
        row = servo.approach(case)
        self.assertGreaterEqual(row["x0_margin_m"], 0.0)
        self.assertLess(row["x0_margin_m"], 0.0001)
        case.set_start(row["start_id"], row["q_start_rad"], qd=row["qd_start_rad_s"], start_row=row)

        cfg["initialization"] = {"mode": "direct_ik"}
        direct = prepare_case(cfg)
        with self.assertRaises(StartUnavailable) as failed:
            direct.set_start("outside", direct.robot.q_home)
        self.assertEqual(failed.exception.row["status"], OUTSIDE_X0)
        self.assertLess(failed.exception.row["x0_margin_m"], 0.0)

    def test_goal_entry_pair_keeps_complete_mse_window_and_terminal_measurement(self):
        cfg = load_config("configs/failure_analysis/worm_fr3_axis5.yaml")
        cfg["sim"].update(T_max=2.7, termination="goal_entry")
        cfg["pairing"] = {"mode": "initialization"}
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            config, batch = root / "pilot.yaml", root / "batch"
            config.write_text(yaml.safe_dump(cfg))
            self.assertEqual(main([str(config), "--runs", "1", "--output", str(batch)]), 0)
            with (batch / "runs.csv").open() as handle:
                rows = list(csv.DictReader(handle))
            for row in rows:
                with self.subTest(member=row["member"]):
                    run = batch / "start_000" / row["member"]
                    manifest = json.loads((run / "manifest.json").read_text())
                    stop = manifest["termination"]
                    self.assertEqual(stop["reason"], "goal_entry")
                    self.assertEqual(row["termination_reason"], "goal_entry")
                    self.assertLess(float(row["duration_s"]), cfg["sim"]["T_max"])
                    self.assertGreater(float(row["x0_margin_m"]), 0.0)
                    self.assertGreaterEqual(float(row["position_error_m"]), 0.0)
                    saved = json.loads((run / "metrics.json").read_text())
                    self.assertEqual(evaluate_saved_run(run), saved)
                    self.assertTrue(saved["mse_window_complete"])
                    with np.load(run / "traj.npz") as tr:
                        first = np.flatnonzero(tr["dist_goal"] < 0.001)[0]
                        self.assertEqual(first, len(tr["t"]) - 1)
                        self.assertEqual(tr["t"][-1], stop["duration_s"])
                        self.assertGreater(len(tr["P_ideal_full"]), len(tr["t"]))
                        for field, key in (("Q", "q_rad"), ("QD", "qd_rad_s"), ("P", "tcp_m")):
                            np.testing.assert_array_equal(tr[field][-1], stop["final_state"][key])
                        ideal_entry = round(saved["t_reach_ideal_s"] / cfg["sim"]["dt"])
                        np.testing.assert_allclose(saved["mse_sync_plane_m2"],
                                                   np.mean(tr["err_sync_plane"][:ideal_entry + 1] ** 2))

    def test_goal_entry_before_ideal_window_is_reported_as_incomplete(self):
        ideal = np.array([[0.3, 0, 0], [0.2, 0, 0], [0.05, 0, 0]])
        measured = np.array([[0.3, 0, 0], [0.08, 0, 0]])
        metrics, _, _ = tracking_metrics(
            measured, ideal[:2], np.zeros(3), 1.0, np.array([0.0, 0.1]),
            0.1, np.zeros(3), np.eye(3)[:, :2], ideal_full=ideal, dt=0.1,
        )
        self.assertFalse(metrics["mse_window_complete"])
        self.assertEqual(metrics["mse_window_end_s"], 0.2)
        self.assertEqual(metrics["t_reach_ideal_s"], 0.2)
        for key in ("mse_sync_plane_m2", "rmse_sync_plane_m", "perp_rms_m"):
            self.assertIsNone(metrics[key])

    def test_goal_entry_at_state_zero_skips_physics_for_both_controllers(self):
        cfg = load_config("configs/failure_analysis/worm_fr3_axis5.yaml")
        cfg["initialization"] = {"mode": "direct_ik"}
        cfg["sim"].update(T_max=0.004, success_frac=2.0, n_starts=1, termination="goal_entry")
        with TemporaryDirectory() as tmp:
            for controller in ("pic", "servo"):
                with self.subTest(controller=controller):
                    run = Path(tmp) / controller
                    with patch.object(mujoco, "mj_step", side_effect=AssertionError("goal already entered")):
                        self.assertEqual(run_single({**cfg, "controller": controller}, run, hashes={}), 0)
                    summary = summarize_run("start_000", run, {})
                    self.assertEqual(summary["termination_reason"], "goal_entry")
                    self.assertEqual(summary["duration_s"], 0.0)
                    self.assertEqual(summary["qacc_status"], "no_intervals")
                    self.assertTrue(summary["mse_window_complete"])
                    self.assertEqual(evaluate_saved_run(run)["n_intervals"], 0)

    def test_goal_settled_saves_the_last_measured_sample_for_both_controllers(self):
        cfg = load_config("configs/failure_analysis/worm_fr3_axis5.yaml")
        cfg["initialization"] = {"mode": "direct_ik"}
        cfg["sim"].update(T_max=0.01, success_frac=2.0, n_starts=1)
        with TemporaryDirectory() as tmp:
            for controller in ("pic", "servo"):
                with self.subTest(controller=controller):
                    settled, full = (Path(tmp) / f"{controller}_{mode}" for mode in ("settled", "full"))
                    baseline = {**cfg, "controller": controller,
                                "sim": {**cfg["sim"], "termination": "time_limit"}}
                    self.assertEqual(run_single(baseline, full, hashes={}), 0)
                    settings = {**cfg["sim"], "termination": "goal_settled", "goal_settle_hold_s": 0.004,
                                "goal_settle_speed_m_s": 10.0}
                    self.assertEqual(run_single({**baseline, "sim": settings}, settled, hashes={}), 0)
                    manifest = json.loads((settled / "manifest.json").read_text())
                    stop = manifest["termination"]
                    self.assertEqual(stop["reason"], "goal_settled")
                    self.assertEqual(stop["first_goal_entry_s"], 0.0)
                    self.assertEqual(stop["duration_s"], 0.004)
                    saved_metrics = json.loads((settled / "metrics.json").read_text())
                    self.assertEqual(evaluate_saved_run(settled), saved_metrics)
                    self.assertTrue(saved_metrics["mse_window_complete"])
                    self.assertEqual(saved_metrics["n_intervals"], 4)
                    with np.load(settled / "traj.npz") as tr, np.load(full / "traj.npz") as reference:
                        self.assertEqual(tr["t"][-1], stop["duration_s"])
                        self.assertEqual(stop["hold_window_max_abs_qdot_rad_s"], np.abs(tr["QD"]).max())
                        for field, key in (("Q", "q_rad"), ("QD", "qd_rad_s"), ("P", "tcp_m")):
                            np.testing.assert_array_equal(tr[field][-1], stop["final_state"][key])
                            np.testing.assert_array_equal(tr[field], reference[field][:5])

    def test_goal_settled_requires_a_continuous_hold_and_the_ideal_entry(self):
        sp = SimParams(dt=0.25, T_max=1.5, termination="goal_settled", goal_settle_hold_s=0.5)
        goal = np.zeros(3)
        inside, outside = [0.0005, 0, 0], [0.002, 0, 0]
        # All three world components contribute to the speed, including out of plane.
        slow, fast = [0, 0, 0.0001], [0.00006, 0.00006, 0.00006]
        cases = (
            ("radius exit", [inside] * 2 + [outside] + [inside] * 4, [slow] * 7, 0, 5, "goal_settled"),
            ("speed spike", [inside] * 7, [slow] * 2 + [fast] + [slow] * 4, 0, 5, "goal_settled"),
            ("stationary outside", [outside] * 7, [goal] * 7, 0, 6, None),
            ("late ideal entry", [inside] * 7, [slow] * 7, 4, 4, "goal_settled"),
            ("missing ideal entry", [inside] * 7, [slow] * 7, 7, 6, None),
        )
        model = mujoco.MjModel.from_xml_string("<mujoco/>")
        for name, points, speeds, ideal_entry, expected, reason in cases:
            with self.subTest(case=name):
                position, velocity = np.empty((7, 3)), np.empty((7, 3))
                ideal = np.asarray([outside] * ideal_entry + [inside] * (7 - ideal_entry))
                observed = []
                commanded = []

                def observe(k):
                    position[k], velocity[k] = points[k], speeds[k]
                    observed.append(k)
                    return position[k]

                def command(k, _):
                    commanded.append(k)
                    return Command("joint_torque", np.empty(0), np.empty(0, dtype=int))

                stop = goal_stop(sp, position, goal, 0.001, ideal=ideal, velocity=velocity)
                k, sample, actual_reason = execute_intervals(
                    model, mujoco.MjData(model), 6, observe=observe, command=command, stop=stop
                )
                self.assertEqual((k, actual_reason), (expected, reason))
                self.assertEqual(observed, list(range(expected + 1)))
                self.assertEqual(commanded, list(range(expected)))
                np.testing.assert_array_equal(sample, points[expected])

    def test_axis5_tilted_plane(self):
        cfg = load_config("configs/worm_pic.yaml", ["sim.n_starts=1"])
        cfg["task"]["plane"]["e2"] = [0, 1, 0.3]
        case = build_case(cfg)
        target = case.tgt
        pointing = -np.array([0, -0.3, 1]) / np.sqrt(1.09)
        p, R = case.robot.fk(case.q_start)
        np.testing.assert_allclose(p, case.p0_world, atol=1e-6)
        np.testing.assert_allclose(R @ target.axis_local, pointing, atol=1e-6)
        J = np.eye(6)
        for angle in (0, 0.3, np.pi):
            tilt = Rotation.from_rotvec(angle * np.array([1, 0, 0])).as_matrix()
            rows, _, error = task_rows(J, tilt @ R, target, np.zeros(3), 1)
            self.assertAlmostEqual(error, angle, places=6)
            np.testing.assert_allclose(rows[3:, 3:] @ (tilt @ R @ target.axis_local), 0, atol=1e-12)
        spin = Rotation.from_rotvec(1.2 * target.axis_local).as_matrix()
        self.assertLess(task_rows(J, R @ spin, target, np.zeros(3), 1)[2], 1e-6)
        # Use an exactly aligned/opposed frame to exercise the antipodal branch.
        aligned = Rotation.align_vectors([pointing], [target.axis_local])[0].as_matrix()
        for angle in (0, 0.3, np.pi):
            frame = Rotation.from_rotvec([angle, 0, 0]).as_matrix() @ aligned
            e, basis = target.tilt(frame)
            moment = case.orient.torque(frame @ target.axis_local, e, basis)
            np.testing.assert_allclose(moment, case.orient.K_r * e, atol=1e-12)
            self.assertAlmostEqual(np.linalg.norm(e), angle)
            self.assertAlmostEqual(moment @ (frame @ target.axis_local), 0)
            if angle > 0:
                corrected = Rotation.from_rotvec(e).apply(frame @ target.axis_local)
                np.testing.assert_allclose(corrected, pointing, atol=1e-12)

    def test_axis5_pic_moment_has_no_axial_component_near_pi(self):
        desired = np.array([3.0, -5.0, 7.0]) / np.sqrt(83.0)
        target = Target("axis5", a_des=desired)
        orient = orientation_params(None, None, {"orientation": "axis5"})
        opposed = Rotation.align_vectors([-desired], [target.axis_local])[0].as_matrix()
        phi = np.pi / 8
        direction = perp_basis(desired) @ [np.cos(phi), np.sin(phi)]
        for gap in (0.0, 1.1e-15, 1e-10):
            with self.subTest(gap=gap):
                R = Rotation.from_rotvec(gap * direction).as_matrix() @ opposed
                axis = R @ target.axis_local
                error, basis = target.tilt(R)
                torque = orient.torque(np.zeros(3), error, basis)
                self.assertAlmostEqual(np.linalg.norm(error), np.pi - gap, places=13)
                self.assertLess(abs(torque @ axis), 1e-9)

    def test_replay_validates_saved_state_without_ik(self):
        cfg = start_config(load_config("configs/worm_pic.yaml", ["sim.n_starts=1"]), 2, 1)
        case = build_case(cfg)
        row = case.starts.record(case.q_start)
        self.assertEqual(row["start_id"], "start_001")
        with patch("sim.starts.multistart_ik", side_effect=AssertionError("replay ran IK")):
            servo = build_case({**cfg, "controller": "servo"}, start_row=row)
            np.testing.assert_array_equal(servo.q_start, case.q_start)
            for field, value in (("q_start_rad", [0]*7), ("qd_start_rad_s", [1]*7),
                                 ("q_start_rad", case.starts.q_ref), ("status", "complete")):
                with self.subTest(field=field), self.assertRaises(ValueError):
                    build_case(cfg, start_row={**row, field: value})
            moved = deepcopy(cfg)
            moved["task"]["center"][0] += 0.01
            with self.assertRaisesRegex(ValueError, "incompatible"):
                build_case(moved, start_row=row)

    def test_no_replacement_and_missing_pair(self):
        cfg = load_config("configs/worm_pic.yaml", ["sim.n_starts=1"])
        case = build_case(cfg, start_id="s")
        self.assertEqual(case.starts.lower_sigma(case.ik, 0.01)["status"], NO_PAIR)
        cfg["task"]["center"][0] = 10
        with self.assertRaises(StartUnavailable) as failed:
            build_case(cfg, start_id="s")
        self.assertEqual((failed.exception.row["start_id"], failed.exception.row["status"]), ("s", NO_IK))

    def test_prescribed_lock_and_task_rank(self):
        cfg = load_config("configs/worm_pic.yaml", ["sim.n_starts=1"])
        with self.assertRaisesRegex(ValueError, "lock angle"):
            comparison_configs(cfg, "lock", ("fr3_joint5", 9.0))
        pair = plan_pair(comparison_configs(cfg, "lock", ("fr3_joint5", 0.2)), "s", "lock", None)
        np.testing.assert_array_equal(pair["free"]["q_start_full_rad"], pair["locked"]["q_start_full_rad"])
        self.assertEqual(pair["free"]["q_start_rad"][4], 0.2)
        self.assertAlmostEqual(pair["locked"]["effective_fixed_joints_rad"]["fr3_joint5"], 0.2)
        self.assertEqual(scaled_sigma_min(np.eye(5, 4), 0.1), 0.0)
        self.assertAlmostEqual(scaled_sigma_min(np.eye(5), 0.1), 0.1)

    def test_original_max_sigma_margin_and_bounded_angles(self):
        cfg = start_config(load_config("configs/worm_pic.yaml", [
            "sim.n_starts=6", "sim.start_criterion=max_sigma_margin", "task.orientation=none",
        ]), 2, 0)
        # Recorded before the changes on c9c1af0, MuJoCo 3.16.0.
        expected = [-0.005666887692003158, -0.24926547791684775, -0.005870037878680272,
                    -2.086161664817612, -0.0013288164914594816, 1.2186386361548023, -0.7853]
        np.testing.assert_allclose(build_case(cfg).q_start, expected, atol=1e-12, rtol=0)
        ur = Robot(UR5E)
        a, b = ur.reference_posture(), ur.reference_posture()
        a[0], b[0] = -3.1, 3.1
        self.assertAlmostEqual(ur.distance_squared(a, b), 6.2**2)

    def test_locked_servo_logs_joint_torque_after_native_clipping(self):
        cfg = load_config("configs/worm_servo.yaml", ["robot=FR3_fixed_J1_J5", "sim.dt=0.1",
                          "sim.T_max=0.1", "plant.servo_enforce_torque_limit=false"])
        case = prepare_case(cfg)
        case.q_start = case.robot.reference_posture()

        def static_command(model, data, n, *, observe, command, after_step, **kwargs):
            command(0, observe(0)).apply(data)
            mujoco.mj_forward(model, data)
            after_step(0)
            observe(1)

        with patch.object(servo, "execute_intervals", static_command), patch.object(
            servo, "ideal_rollout", return_value=np.tile(case.x0_n, (2, 1))
        ):
            result = servo.run(case)
        limit = np.array([87, 87, 87, 12, 12])  # J2, J3, J4, J6, J7.
        command = result["traj"]["tau_cmd"][0]
        saturated = np.abs(command) > limit
        self.assertTrue(saturated.any())
        np.testing.assert_allclose(result["traj"]["tau_applied"][0], np.clip(command, -limit, limit))
        np.testing.assert_array_equal(result["force_sat_steps_per_joint"], saturated)


class PosturePairSmokeTests(unittest.TestCase):
    def test_smoke_alternative_budget_preserves_nominal_q0_and_reports_a_rejected_pair(self):
        cfg = load_config("configs/worm_pic.yaml", ["sim.n_starts=1", "sim.T_max=0.004"])
        # Smoke-test values, not experimental acceptance thresholds.
        acceptance = {"mode": "posture", "min_sigma_drop_fraction": 0.1, "max_sigma_min": 0.06}
        cases = (
            ("baseline", {"mode": "posture"}, 1),
            ("accepted", {**acceptance, "extra_ik_starts": 31}, 0),
            ("rejected_absolute", {**acceptance, "extra_ik_starts": 31, "max_sigma_min": 0.001}, 1),
            ("rejected_relative", {**acceptance, "extra_ik_starts": 31, "min_sigma_drop_fraction": 0.9}, 1),
        )
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = {}
            q0 = {}
            for label, pairing, code in cases:
                with self.subTest(label=label):
                    config, output = root / f"{label}.yaml", root / label
                    config.write_text(yaml.safe_dump({**cfg, "pairing": pairing}))
                    self.assertEqual(main([str(config), "--runs", "1", "--output", str(output)]), code)
                    rows[label] = json.loads((output / "starts.json").read_text())
                    with np.load(output / "start_000/nominal/traj.npz") as tr:
                        q0[label] = tr["Q"][0]
                    np.testing.assert_array_equal(q0[label], rows[label][0]["q_start_rad"])
            self.assertEqual(rows["baseline"][1]["status"], NO_PAIR)
            nominal, alternative = rows["accepted"]
            self.assertEqual(alternative["status"], "valid")
            self.assertEqual(nominal["tcp_start_m"], alternative["tcp_start_m"])
            self.assertNotEqual(nominal["q_start_rad"], alternative["q_start_rad"])
            self.assertLess(alternative["sigma_min_start"], 0.06)
            self.assertLess(alternative["sigma_min_start"], 0.9 * nominal["sigma_min_start"])
            np.testing.assert_array_equal(q0["accepted"], q0["baseline"])
            for label in ("rejected_absolute", "rejected_relative"):
                rejected = rows[label][1]
                self.assertEqual(rejected["status"], NO_PAIR)
                self.assertEqual(rejected["lowest_distinct_candidate_sigma_min"], alternative["sigma_min_start"])
                self.assertFalse((root / label / "start_000/lower_sigma/traj.npz").exists())
                np.testing.assert_array_equal(q0[label], q0["baseline"])


class PlacementSearchSmokeTests(unittest.TestCase):
    def test_smoke_placement_search_validates_sigma_beyond_the_first_waypoint(self):
        cfg = load_config("configs/worm_pic.yaml", ["sim.n_starts=1", "sim.T_max=8.0"])
        # Kinematic smoke-test values.
        search = {"min_sigma_min": 0.01, "waypoints": 21, "max_joint_step_rad": 0.2,
                  "candidates": [{"task": {"center": [10, 0, 0.5]}}, {}]}
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = root / "search.yaml"
            for label, threshold, expected in (("found", 0.01, 0), ("missing", 0.073, 1)):
                output = root / label
                config.write_text(yaml.safe_dump({
                    **cfg, "placement_search": {**search, "min_sigma_min": threshold},
                }))
                self.assertEqual(main([str(config), "--check", "--output", str(output)]), expected)
                report = json.loads((output / "placement_search.json").read_text())
                self.assertEqual(report["candidates"][0]["status"], "invalid_start")
                trial = report["candidates"][1]
                self.assertFalse(list(output.rglob("traj.npz")))
                if expected == 0:
                    placed = load_config(output / "placement.yaml")
                    self.assertNotIn("placement_search", placed)
                    self.assertEqual(placed["task"]["center"], cfg["task"]["center"])
                    self.assertEqual(trial["status"], "accepted")
                    self.assertEqual(trial["waypoints_checked"], 21)
                    self.assertGreaterEqual(trial["sigma_min_checked"], threshold)
                else:
                    self.assertFalse((output / "placement.yaml").exists())
                    self.assertEqual(trial["status"], "below_sigma_threshold")
                    self.assertGreater(trial["waypoints_checked"], 1)
                    self.assertGreater(trial["sigma_min_start"], threshold)
                    self.assertLess(trial["sigma_min_checked"], threshold)


class PostureDiagnosticsSmokeTests(unittest.TestCase):
    def test_smoke_diagnostics_keep_scaled_sigma_and_servo_dls_distinct(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for controller in ("pic", "servo"):
                with self.subTest(controller=controller):
                    config, output = root / f"{controller}.yaml", root / controller
                    cfg = load_config("configs/worm_pic.yaml", [
                        f"controller={controller}", "sim.n_starts=1", "sim.T_max=0.004",
                        "sim.ik.eps=1.0",  # Smoke-test value that activates servo DLS.
                    ])
                    config.write_text(yaml.safe_dump({**cfg, "diagnostics": True}))
                    self.assertEqual(main([str(config), "--runs", "1", "--output", str(output)]), 0)
                    with (output / "runs.csv").open() as handle:
                        row = next(csv.DictReader(handle))
                    with np.load(output / "start_000/traj.npz") as tr:
                        self.assertEqual(float(row["sigma_min_start"]), tr["sigma_min_task"][0])
                        self.assertEqual(float(row["t_sigma_min_s"]), tr["t"][np.argmin(tr["sigma_min_task"])])
                        self.assertEqual(float(row["peak_abs_qd_rad_s"]), np.abs(tr["QD"]).max())
                        self.assertEqual(float(row["peak_abs_applied_torque_nm"]), np.abs(tr["tau_applied"]).max())
                        self.assertEqual(row["task_rank_min"], "5")
                        self.assertEqual(row["task_rank_changes"], "0")
                        self.assertEqual(row["actuator_saturation_steps"], "0")
                        self.assertNotEqual(row["mse_sync_plane_m2"], "NA")
                        if controller == "pic":
                            self.assertEqual(row["pic_projector_rank_min"], "5")
                            self.assertEqual(row["pic_projector_rank_changes"], "0")
                            self.assertEqual(row["servo_dls_active_steps"], "NA")
                        else:
                            self.assertEqual(row["pic_projector_rank_min"], "NA")
                            self.assertEqual(row["servo_dls_active_steps"], "4")
                            self.assertEqual(float(row["servo_dls_first_active_s"]), 0)
                            self.assertEqual(len(tr["servo_dls_lambda2"]), 4)
                            self.assertGreater(tr["servo_dls_lambda2"].min(), 0)
                            solver_sigma = float(row["servo_dls_min_sigma_unscaled"])
                            self.assertEqual(solver_sigma, tr["servo_dls_sigma_min_unscaled"].min())
                            self.assertGreater(solver_sigma, float(row["sigma_min_run"]))


class PerturbationSmokeTests(unittest.TestCase):
    def test_smoke_perturbation_five_obstacle_green_calibration_and_replay(self):
        config = "configs/perturbation/five_obstacle_smoke.yaml"
        with TemporaryDirectory() as tmp:
            nominal, pushed, batch = (Path(tmp) / name for name in ("nominal", "pushed", "batch"))
            self.assertEqual(main([config, "--set", "perturbation.enabled=false",
                                   "--output", str(nominal)]), 0)
            self.assertEqual(main([config, "--start-list", str(nominal / "starts.json"),
                                   "--start-id", "start_000", "--output", str(pushed)]), 0)
            metrics = json.loads((pushed / "metrics.json").read_text())
            saved = json.loads((pushed / "starts.json").read_text())[0]["perturbation"]
            self.assertEqual(saved["calibration"]["status"], "bisected")
            self.assertEqual(saved["calibration"]["region"], "green")
            self.assertEqual(metrics["barrier_exit_status"], "evaluated")
            self.assertFalse(metrics["domain_exit"])
            self.assertFalse(metrics["barrier_exit"])
            self.assertGreaterEqual(metrics["min_green_clearance_m"], 0.001)
            self.assertLess(metrics["min_green_clearance_m"], metrics["min_box_clearance_m"])
            self.assertEqual(metrics["min_green_clearance_m"], saved["calibration"]["achieved_clearance_m"])
            self.assertGreater(metrics["recovery_max_deflection_m"], 0)
            self.assertGreater(metrics["original_ideal_mse_xy_m2"], metrics["post_pulse_ideal_mse_xy_m2"])
            with np.load(nominal / "traj.npz") as control, np.load(pushed / "traj.npz") as disturbed:
                np.testing.assert_array_equal(control["P"], disturbed["P_control"])
                np.testing.assert_array_equal(disturbed["P"][120, :2], disturbed["P_ideal_post_pulse"][0, :2])
                self.assertEqual(control["t"][-1], 0.2)
                self.assertEqual(disturbed["t"][-1], 0.2)
            with patch("experiment.calibrate_pulse", side_effect=AssertionError("replay calibrated again")):
                self.assertEqual(main([config, "--set", "perturbation.duration_s=0.001", "--runs", "1",
                                       "--start-list", str(pushed / "starts.json"), "--output", str(batch)]), 0)
            replayed = batch / "start_000"
            assert_same_trajectory(pushed / "traj.npz", replayed / "traj.npz")
            self.assertEqual(json.loads((pushed / "metrics.json").read_text()),
                             json.loads((replayed / "metrics.json").read_text()))
            self.assertIn("min_green_clearance_m", (batch / "runs.csv").read_text().splitlines()[0])

    def test_smoke_perturbation_robot_task_and_controller_matrix(self):
        for robot in ("FR3", "FR3_fixed_J3", "UR5e"):
            for orientation in ("none", "axis5"):
                for controller in ("pic", "servo"):
                    with self.subTest(robot=robot, orientation=orientation, controller=controller):
                        cfg = load_config("configs/worm_pic.yaml", [
                            f"robot={robot}", f"task.orientation={orientation}", f"controller={controller}",
                            "sim.T_max=0.04", "perturbation.enabled=true",
                            "perturbation.trigger={time_s: 0.005}",
                            "perturbation.direction={mode: world, vector: [0, 1, 0]}",
                            "perturbation.amplitude_N=5.0", "perturbation.duration_s=0.01",
                            "perturbation.barrier_checkpoint=missing-local-barrier/model_b.pth",
                            "perturbation.starts.start_000={amplitude_N: 7.0, trigger: {arc_fraction: 0.3}, "
                            "direction: {mode: path_normal, sign: -1}}",
                        ])
                        with TemporaryDirectory() as tmp:
                            path = Path(tmp) / "smoke"
                            self.assertEqual(run_single(cfg, path), 0)
                            with np.load(path / "traj.npz") as tr:
                                force = tr["physics_F_ext"]
                                mask = np.any(force != 0, axis=1)
                                self.assertEqual(mask.sum(), 10)
                                np.testing.assert_allclose(np.linalg.norm(force[mask], axis=1), 7.0)
                                self.assertTrue(np.isfinite(tr["qacc"]).all())
                            metrics = json.loads((path / "metrics.json").read_text())
                            self.assertEqual(metrics["barrier_exit_status"], "unavailable")
                            self.assertNotIn("barrier_exit", metrics)
                            self.assertGreater(metrics["recovery_max_deflection_m"], 0)

    def test_smoke_perturbation_box_only_and_unavailable_green(self):
        cfg = load_config("configs/worm_pic.yaml", [
            "sim.T_max=0.06", "perturbation.enabled=true", "perturbation.trigger={time_s: 0.01}",
            "perturbation.direction={mode: nearest_x}", "perturbation.duration_s=0.025",
            "perturbation.barrier_checkpoint=missing-local-barrier/model_b.pth",
            "perturbation.calibration={region: box, min_clearance_m: 0.004, max_amplitude_N: 300}",
        ])
        with TemporaryDirectory() as tmp:
            box, green = (Path(tmp) / name for name in ("box-only", "green-unavailable"))
            self.assertEqual(run_single(cfg, box), 0)
            metrics = json.loads((box / "metrics.json").read_text())
            self.assertEqual(metrics["calibration"]["region"], "box")
            self.assertEqual(metrics["barrier_exit_status"], "unavailable")
            self.assertFalse(metrics["domain_exit"])
            self.assertGreaterEqual(metrics["min_box_clearance_m"], 0.004)
            self.assertNotIn("min_green_clearance_m", metrics)

            cfg["perturbation"]["calibration"]["region"] = "green"
            self.assertEqual(run_single(cfg, green), 1)
            manifest = json.loads((green / "manifest.json").read_text())
            self.assertEqual(manifest["perturbation"]["barrier_status"], "unavailable")
            self.assertEqual(manifest["perturbation"]["calibration"]["status"], "unavailable")
            self.assertFalse((green / "traj.npz").exists())


class HeadroomSmokeTests(unittest.TestCase):
    def test_smoke_headroom_k1_start_001_matches_uniform(self):
        cfg = start_config(load_config("configs/worm_pic.yaml", ["sim.T_max=0.004"]), 2, 1)
        case = build_case(cfg)
        row = case.starts.record(case.q_start)
        self.assertEqual(row["start_id"], "start_001")
        with TemporaryDirectory() as tmp:
            uniform, headroom = Path(tmp) / "uniform", Path(tmp) / "headroom"
            self.assertEqual(run_single(cfg, uniform, start_row=row), 0)
            cfg["plant"].update(torque_limit_mode="headroom", headroom_k=1.0)
            self.assertEqual(run_single(cfg, headroom, start_row=row), 0)
            assert_same_trajectory(uniform / "traj.npz", headroom / "traj.npz")

    def test_smoke_headroom_uses_effective_frictionloss(self):
        name = "FR3_fixed_J3"
        for synthetic, enabled in ((None, True), ("absolute", True), ("absolute", False)):
            with self.subTest(synthetic=synthetic, enabled=enabled):
                robot = Robot(ROBOTS[name])
                expected = robot.model.dof_frictionloss[robot.dadr].copy()
                if synthetic:
                    robot.model.dof_frictionloss[:] = 0.0
                    expected = synthetic_frictionloss(name, synthetic)
                expected *= 0.25 if enabled else 0.0
                artifact, _ = load_gravity_artifact(robot)
                report = apply_plant(robot, {
                    "torque_limit_mode": "headroom", "headroom_k": 0.0, "headroom_margin": 0.05,
                    "dof_frictionloss_scale": 0.25, "friction_enabled": enabled,
                    "synthetic_friction": synthetic,
                })
                np.testing.assert_array_equal(report["applied"]["dof_frictionloss_Nm"], expected)
                base = 1.05 * np.asarray(artifact["worst_Nm"]) + expected
                np.testing.assert_array_equal(report["headroom"]["base_torque_Nm"], base)
                np.testing.assert_array_equal(report["applied"]["torque_limit_Nm"], base)

    def test_smoke_headroom_holds_reference_and_worst_pose(self):
        for name, locks in GRAVITY_MODELS.items():
            robot = Robot(ROBOTS[name], fixed_joints_rad=locks)
            artifact, _ = load_gravity_artifact(robot)
            limiting_joint = np.argmax(np.asarray(artifact["worst_Nm"]) / artifact["nominal_Nm"])
            poses = {"q_ref": robot.reference_posture().tolist(),
                     "worst": artifact["worst_q_rad"][limiting_joint]}
            for label, q in poses.items():
                with self.subTest(robot=name, pose=label):
                    cfg = load_config("configs/worm_pic.yaml")
                    cfg["robot"] = name
                    cfg["task"].update(orientation="none", q_start_rad=q, q_start_robot=name)
                    if locks is not None:
                        cfg["task"]["fixed_joints_rad"] = locks
                    cfg["sim"].update(T_max=5.0, start_criterion="nearest_ref")
                    cfg["plant"].update(torque_limit_mode="headroom", headroom_k=0.0,
                                        headroom_margin=0.05)
                    cfg["pic"].update(use_f=False, gravity_comp="plant")
                    cfg["pic"]["null_space"]["enabled"] = False
                    case = build_case(cfg)
                    self.assertTrue(StartProblem(case, label).valid_candidate(case.q_start))
                    sv = position_servo_map(case.robot)
                    np.testing.assert_array_equal(sv.force_hi, case.tau_limit)
                    np.testing.assert_array_equal(sv.force_lo, -case.tau_limit)
                    result = pic.run(case, compute_tracking=False)
                    np.testing.assert_array_equal(result["traj"]["tau_limit"], case.tau_limit)
                    p = result["traj"]["P"]
                    drift_mm = 1000.0 * np.linalg.norm(p - p[0], axis=1).max()
                    torque = result["torque"]
                    any_sat = torque["n_clip_steps"] / result["n_steps"]
                    max_joint_sat = max(torque["n_clip_per_joint"]) / result["n_steps"]
                    print(f"SMOKE hold {name} {label}: drift_mm={drift_mm:.9g}, "
                          f"any_sat={any_sat:.6g}, max_joint_sat={max_joint_sat:.6g}", flush=True)
                    self.assertTrue(result["finite"])
                    self.assertLess(drift_mm, 1.0)

    def test_smoke_static_start_status_preserves_selected_pose(self):
        cfg = start_config(load_config("configs/worm_pic.yaml", ["sim.T_max=0.004"]), 2, 1)
        nominal = build_case(cfg)
        row = nominal.starts.record(nominal.q_start)
        cfg["plant"]["torque_limit_scale"] = 0.001
        with TemporaryDirectory() as tmp:
            for label, saved in (("selected", None), ("replayed", row)):
                with self.subTest(start=label):
                    output = Path(tmp) / label
                    self.assertEqual(run_single(cfg, output, start_row=saved), 1)
                    manifest = json.loads((output / "manifest.json").read_text())
                    rejected = json.loads((output / "starts.json").read_text())[0]
                    self.assertEqual(manifest["initialization_status"], STATIC_UNHOLDABLE)
                    self.assertEqual(manifest["failure_stage"], "static_hold")
                    self.assertEqual(rejected["start_id"], row["start_id"])
                    self.assertEqual(rejected["q_start_rad"], row["q_start_rad"])
                    self.assertFalse((output / "traj.npz").exists())
                    summary = summarize_run(row["start_id"], output, {})
                    self.assertEqual(summary["initialization_status"], STATIC_UNHOLDABLE)
                    self.assertIsNone(summary["goal_failure"])
            cfg["plant"]["torque_limit_scale"] = 1.0
            np.testing.assert_array_equal(build_case(cfg, start_row=rejected).q_start, nominal.q_start)

    def test_smoke_rejects_incompatible_headroom_limits_before_rollout(self):
        for changes, message in (
            ({"headroom_margin": 2.0}, "at or above nominal torque"),
            ({"dof_frictionloss_scale": 100.0}, "base torque is at or above nominal torque"),
            ({"torque_limit_scale": 0.5}, "torque_limit_scale=1"),
        ):
            with self.subTest(plant=changes):
                cfg = load_config("configs/worm_pic.yaml")
                cfg["plant"].update(torque_limit_mode="headroom", **changes)
                with self.assertRaisesRegex(ValueError, message):
                    prepare_case(cfg)
        cfg = load_config("configs/worm_pic.yaml", ["robot=FR3_fixed_J6"])
        cfg["task"]["fixed_joints_rad"] = {"fr3_joint6": 1.57079}
        cfg["plant"]["torque_limit_mode"] = "headroom"
        with self.assertRaisesRegex(ValueError, "MJCF or lock angles"):
            prepare_case(cfg)

        envelope = json.loads(gravity_artifact_path("FR3").read_text())
        envelope["data"]["worst_Nm"][0] += 1.0
        with TemporaryDirectory() as tmp:
            changed = Path(tmp) / "FR3.json"
            changed.write_text(json.dumps(envelope))
            with self.assertRaisesRegex(ValueError, "artifact hash mismatch"):
                load_gravity_artifact(Robot(ROBOTS["FR3"]), path=changed)
