# Feasibility-Aware Dynamical Systems for Imitation Learning

Evaluate whether learned dynamical systems can be tracked in MuJoCo while
respecting robot limits and avoiding obstacles. Supports FR3, fixed-joint and
mass variants, and UR5e with PIC torque control or position servo control.

## Quick start

Install [requirements.txt](requirements.txt) and place the checkpoints, metadata,
and demonstrations listed in [configs/models.yaml](configs/models.yaml) under
`data/`.

```bash
python -B main.py configs/five_obstacle_pic.yaml --check
python -B main.py configs/five_obstacle_pic.yaml --output results/example
python -B -m evaluation.aggregate results/example
python -B -m evaluation.plots results/example
```

Use a new output directory for each run. Add `--runs N` for a seeded batch or
`--set KEY=VALUE` to override a config value. Use the same experiment YAML for
each robot by setting `--set robot=UR5e`, for example. The Five Obstacle PIC
and Worm PIC YAMLs solve start IK with `closest_to_reference` and use
XYZ plus tool direction by default. Pass `--set task.orientation=hold` for
the 6D task or `--set diagnostics=true` for extra diagnostics. A saved nominal
start can also be replayed by either entry point.

All models run at their learned velocity, `dx_n/dt = f_n(x_n)`. The task
embedding maps that velocity to world coordinates. Historical YAMLs can be
reused. The loader discards their retired `time_rate` and `ds_speed_factor`
settings when resolving a new run.

The original position-only Five Obstacle and Worm PIC setups use
`--set task.orientation=none --set sim.start_criterion=max_sigma_margin`.

To plot one saved run from a batch, pass the batch folder and its start ID:

```bash
python -B -m evaluation.plots results/my_batch --start-id start_001
```

Choose a completed start from `runs.csv`. Repeat `--start-id` to overlay runs.
The figure is saved to `results/my_batch/plots/trajectory_selected.png`.

For barrier plots, place the matching `model_b.pth` alongside `model_f.pth`
before the run so the manifest records its hash. `--barrier-model PATH` can
locate another copy of that checkpoint with the matching `model_f.pth` beside it.

## Start posture and orientation

The DS start `x0_n` comes from the demonstration, an explicit coordinate, or the
indexed sample from `multistart.seed`. The embedding maps it to the world TCP
target, including `out_of_plane_offset_m`. The legacy single-run path first
tries `task.q_start_rad` for the matching joint layout. It reports FK error
and accepts that branch even when it misses a 3D or 6D target. Otherwise
`multistart_ik` starts from `q_home` and draws the remaining seeds using
`sim.seed`. The original batch clears `q_start_rad` at each index.
`max_sigma_margin` still maximizes the original unscaled IK score among
converged candidates above the preferred margin, with its original fallback.
Both controllers set MuJoCo qpos to the chosen vector and qvel to zero.

| `task.orientation` | Start IK | PIC orientation feedback | Servo orientation feedback |
| --- | --- | --- | --- |
| `none` | TCP position | Free, logs rotation from initial frame | Free, logs rotation from initial frame |
| `damped` | TCP position | Damps all three world angular velocities, logs drift | Free, logs drift |
| `hold` | Position and full `R_des` | Restores `R_des` and damps angular velocity | Commands angular velocity towards `R_des` |
| `axis5` | Position and tool direction | Tilt stiffness `K_r` and tilt damping `D_tilt` | Commands two tilt rates |

`hold` defaults to the world rotation `diag(1,-1,-1)`. Start positions use
XYZ even for a legacy planar `position_mode: xy` rollout. The 5D mode requires
`position_mode: xyz`. Its two angular rows span the plane perpendicular to the
**current** world tool axis. A half-turn uses a deterministic perpendicular
correction axis. Rotation about the tool axis generates zero orientation
error and zero orientation-task damping. The independently configured PIC
null-space joint damping and the physical joint damping still apply.

For Five Obstacle and Worm, the FR3 site is 0.107 m along link 7's +Z
with identity site rotation. The direction from wrist to virtual tip is site
+Z. On UR5e the same site +Z points along wrist 3's +Y toward the site at
(0, 0.1, 0) m. `tool_direction_world: inward_plane_normal` targets the negative
cross product of the embedding's orthonormal drawing axes, including tilted
planes. An explicit world unit 3-vector also works. The virtual tip uses the
existing attachment site. There is no pen surface contact model.

## Nominal starts and replay

Select `sim.start_criterion: closest_to_reference` to solve for the
Cartesian target even in a config that contains an older fixed joint start.
The reference in radians is the named MJCF `home` keyframe, verified against
the model joint names, order and limits.

| Model | Joint order | Home reference [rad] |
| --- | --- | --- |
| FR3 | fr3_joint1 … fr3_joint7 | 0, 0, 0, −1.57079, 0, 1.57079, −0.7853 |
| UR5e | shoulder_pan, shoulder_lift, elbow, wrist_1, wrist_2, wrist_3 (all suffixed `_joint`) | −1.5708, −1.5708, 1.5708, −1.5708, −1.5708, 0 |

Reduced arms use the `home` in their registered MJCF with the removed axes
omitted. Each start tries this reference first. The remaining uniform joint
seeds depend on `sim.seed` and `start_id`. Candidates must pass FK position
and angular tolerances, joint limits, model contact detection and supported
TCP obstacle membership tests (boundary included in the unsafe set). The
minimum sum of squared joint differences wins, in seed order on ties. Only
unlimited hinges wrap around. All registered FR3 and UR5e axes have stops.

The single-joint variants `FR3_fixed_J2`, `FR3_fixed_J4`, and `FR3_fixed_J6`
use default lock angles of 0.40, −1.75, and 1.80 rad, respectively.

Nominal single runs and batches write `starts.json` with the normalized and
world target, measured TCP, active and full angles, zero velocity, reference,
seed, status, model hash, site, locks, placement, task and collision-check
availability. Replay restores the row's normalized coordinate and validates
its FK, limits, contacts and task against the current config before stepping.
`starts.csv` remains the execution plan and `runs.csv` the results table.
An unreachable target keeps its ID and gets no trajectory or goal failure.

```bash
python -B main.py configs/worm_pic.yaml --output results/nominal
python -B main.py configs/worm_pic.yaml --runs 2 --output results/nominal-batch
python -B main.py configs/worm_pic.yaml --start-list results/nominal-batch/starts.json --start-id start_001 --output results/replay
python -B main.py configs/worm_pic.yaml --runs 2 --set 'pairing={mode: posture, min_sigma_gap: 0.0001}' --output results/postures
python -B main.py configs/worm_pic.yaml --runs 2 --set 'pairing={mode: lock, fixed_joints_rad: {fr3_joint5: 0.2}}' --output results/locks
python -B main.py configs/worm_pic.yaml --runs 2 --set 'pairing={mode: robot}' --output results/robots
```

Use a fresh output directory. For a four-step smoke run append
`--set sim.T_max=0.004`; `--set sim.n_starts=6` limits IK to six seeds
per target. To replay a pair member, use its `config_resolved.yaml` with
the batch's `--start-list`, `--start-id` and `--member` (for example
`lower_sigma` or `locked`). To replay several rows, use `--runs N`
instead of selecting one ID. A batch containing an unavailable start returns
exit code 1 after writing its tables.

Run the start and replay regression tests with
`python -B -m unittest discover -s tests -p test_starts.py`.

### Home approach for Failure Analysis

Use `failure_analysis: true` in new Failure Analysis YAMLs, as in the
[Worm FR3 `axis5` pilot](configs/failure_analysis/worm_fr3_axis5.yaml). The
protocol drives the selected plant from its MJCF `home` to the sampled TCP
target by default. The measured TCP must be inside `X0` at DS time zero.
`starts.json` and `runs.csv` report the measured TCP start error and signed
`X0` boundary margin in metres. A positive margin places the TCP inside the
box. An approach failure appears in the run table with its reason.

```bash
python -B main.py configs/failure_analysis/worm_fr3_axis5.yaml --runs 1 --output results/worm-approach
```

Set `pairing: {mode: initialization}` in the YAML to compare the approach and
direct IK at each shared TCP target. Use `initialization: {mode: direct_ik}`
for a standalone direct start. YAMLs without `failure_analysis` or
`initialization` select the historical start path. With the saved resolved
YAML, `--start-list` restores the recorded DS start, including joint velocity
in version 2 rows. Running the approach YAML without `--start-list` drives
from home again.

The Worm pilot selects `sim.termination: goal_settled`. It stops when the
measured TCP has stayed inside the 1 mm radius with 3D speed at or below
`sim.goal_settle_speed_m_s: 0.0001` for `sim.goal_settle_hold_s: 1.0` seconds,
and the measured trajectory covers the MSE/RMSE window through the first
ideal entry. If the ideal reference never enters the goal, the run reaches
`sim.T_max`. The manifest records first measured entry, DS duration, stop
reason, final goal distance, and final measured state. For a settled stop,
it also records the start of the final hold window and its maximum absolute
joint velocity in rad/s.

Use `goal_entry` to stop at the first measured sample inside the radius.
This is the default for other Failure Analysis YAMLs. Use `time_limit` to
record the full horizon, as required for matched perturbation trials. If
`mse_window_complete` is false, the windowed RMS metrics are unavailable.

## TCP perturbation smoke tests

Enable `perturbation` in YAML to run one TCP force pulse with a matched, undisturbed
TCP control. Both simulations use the same robot, plant, controller, and initial
joint state. The legacy `disturbance` block must be disabled for these runs.
`perturbation.enabled` defaults to false for new runs. A saved perturbed start
replays its exact time, duration, and world force vector. Set
`perturbation.enabled: false` explicitly to run an undisturbed control from that row.

Use a fixed trigger `trigger: {time_s: 0.04}` or a progress trigger
`trigger: {arc_fraction: 0.3}`. The progress trigger uses the first ideal sample
at or above that fraction of the arc length to first ideal goal entry, or to the
end of the horizon when there is no entry. Time and duration must fit on the
physics grid. Direction modes are:

- `{mode: world, vector: [0, 1, 0]}` normalizes a world vector.
- `{mode: path_normal, sign: -1}` uses the signed normal to the ideal tangent
  in the plane of the first two embedding axes. The default sign is +1.
- `{mode: nearest_x}` points toward the closest face of the box `X` from the
  matched control TCP at onset. Ties follow model axis order, then lower face.

Set `amplitude_N` for a fixed pulse or choose `calibration`. A YAML
`perturbation.starts` mapping overrides settings for individual start IDs.
For example, this changes the duration for one start and disables another:

```yaml
perturbation:
  enabled: true
  trigger: {time_s: 0.04}
  direction: {mode: world, vector: [0, 1, 0]}
  amplitude_N: 5
  duration_s: 0.02
  starts:
    start_001: {duration_s: 0.03}
    start_003: {enabled: false}
```

### Green-region calibration

`calibration.region` defaults to `green` for `X ∩ {B ≤ 0}`. The solver tests
the undisturbed control and the configured amplitude cap, then bisects a
passing/failing bracket for the chosen direction. It measures clearance over
all logged physics states, including before onset and after the pulse. The
saved result records the passing amplitude, bracket, and observed minimum.
`amplitude_limit` means the cap itself passed. Bisection finds a passing
amplitude in its bracket with the configured force resolution.

Inside `X`, the distance to its boundary is the smallest face gap. Outside,
depth is the Euclidean distance back to the box. For 2D models, the distance
to `B=0` is the shortest Euclidean distance to the linearly interpolated
contour segments on a 401 × 401 grid in `X`. In 3D it is estimated from the
nearest interpolated zero crossing on a 65 × 65 × 65 grid of edges. The
embedding scale converts these distances to metres. The green clearance is
the smaller of the box and barrier distances, signed by the measured side.
The barrier sign is evaluated directly at each in-box TCP sample. These
measurements use the logged timestamps and a discrete contour estimate.

The default checkpoint is the selected model's sibling `model_b.pth`.
An explicit `perturbation.barrier_checkpoint` must have a matching sibling
`model_f.pth`. If the checkpoint is unavailable, fixed pulses still report
box events and green calibration reports `unavailable`.
`calibration.region: box` explicitly requests a box-only test.

### Five Obstacle matched pair and replay

```bash
python -B main.py configs/perturbation/five_obstacle_smoke.yaml \
  --set perturbation.enabled=false --output results/five-obstacle-smoke-control
python -B main.py configs/perturbation/five_obstacle_smoke.yaml \
  --start-list results/five-obstacle-smoke-control/starts.json --start-id start_000 \
  --output results/five-obstacle-smoke-pulsed
python -B main.py configs/perturbation/five_obstacle_smoke.yaml \
  --start-list results/five-obstacle-smoke-pulsed/starts.json --start-id start_000 \
  --output results/five-obstacle-smoke-replay
cmp results/five-obstacle-smoke-{pulsed,replay}/traj.npz
```

Inspect `starts.json` and `manifest.json` for the applied pulse and calibration,
`metrics.json` for the measured results, and `traj.npz` for `physics_F_ext`,
`P_control`, `P_ideal`, `P_ideal_post_pulse`, and the distance traces.
`config_resolved.yaml` records the YAML inputs. Batch runs expose the same
metrics in `runs.csv`.

| Metric | Reference and time window | Unit |
| --- | --- | --- |
| `recovery_max_deflection_m` | Maximum synchronized 3D distance to the matched undisturbed TCP, from onset to the final sample | m |
| `recovery_time_s` | Time from pulse end to the first synchronized distance ≤ `recovery_epsilon_m`, or null if the TCP never entered the band | s |
| `original_ideal_mse_xy_m2`, `original_ideal_dtw_xy_m` | Original ideal rollout, from pulse end to the final sample using the same timestamps | m², m |
| `post_pulse_ideal_mse_xy_m2`, `post_pulse_ideal_dtw_xy_m` | Ideal rollout restarted at the measured TCP projected into model coordinates at pulse end, through the final sample | m², m |
| `domain_exit*`, `barrier_exit*`, minimum clearance | Outside `X` and strict `B > 0` inside `X`, over the full run. Durations sum sample intervals whose left endpoint is outside. Depths use the distances above. | flag, s, m |
| `recovery_peak_applied_torque_Nm`, `recovery_peak_qacc_rad_s2`, `recovery_saturation_*` | Onset through the last executed interval. Saturation uses PIC clipping or the servo's actuator and joint limits. | Nm, rad/s², intervals, fraction |
| `success`, `final_distance_m`, `t_reach_s` | Configured goal radius and goal position. Success and error at the final sample, first entry over the full run. | flag, m, s |

Both MSEs use synchronized squared planar Euclidean error in the first two
task coordinates. Both DTWs use the existing mean planar distance after arc
length resampling.

Small fixed-pulse examples for CShape, GShape, NShape, PShape, and Worm:

```bash
for shape in cshape gshape nshape pshape worm; do
  python -B main.py "configs/perturbation/${shape}_smoke.yaml" \
    --output "results/${shape}-perturbation-smoke"
done
python -B -m unittest discover -s tests -p test_starts.py -k smoke_perturbation
```

## Reduced torque limits

`plant.torque_limit_mode` defaults to `uniform` and keeps
`torque_limit_scale × nominal torque`. PIC applies that vector directly when
clipping is enabled. The native FR3 servo also enforces the MJCF joint
`actuatorfrcrange`, so a uniform factor above 1 raises the PIC cap while
the FR3 servo remains capped at nominal torque.

`headroom` loads a gravity reference for the configured robot and lock
angles. It sets each joint cap to
`base + headroom_k × (nominal − base)`, where
`base = (1 + headroom_margin) × max |gravity torque| + frictionloss`.
Use the plant's frictionloss after synthesis and scaling, with zero when
friction is disabled. The defaults in
headroom mode are `headroom_k: 1.0` and `headroom_margin: 0.05`.
Use `torque_limit_scale: 1.0`, nominal mass, gravity and center of mass,
and enabled torque limits. A base torque at or above the nominal
torque is a configuration error. The [gravity references and measurements](configs/headroom/README.md)
give the supported lock angles and the offline generation command.

The run YAMLs declare the headroom defaults so each key can be overridden individually.

```yaml
plant:
  torque_limit_mode: headroom
  headroom_k: 0.25
  headroom_margin: 0.05
```

Run any of the five settings on the same saved start with the existing
`--set` option.

```bash
for k in 1 0.5 0.25 0.1 0.05; do
  python -B main.py configs/worm_pic.yaml \
    --set plant.torque_limit_mode=headroom \
    --set "plant.headroom_k=${k}" --set plant.headroom_margin=0.05 \
    --start-list results/verified-starts/batch/starts.json --start-id start_001 \
    --output "results/headroom-fr3-k${k}"
done
```

Once a start pose has been selected or loaded, the same test compares its
gravity demand against each joint cap with friction excluded. A failed
test records `initialization_status: statisch nicht haltbar` and
`failure_stage: static_hold`. The selected ID and joint angles are saved,
and no rollout is generated. The smoke tests exercise this status,
the headroom configuration errors, the uniform replay and 5 s of holding.

```bash
python -B -m unittest discover -s tests -p test_starts.py -k HeadroomSmokeTests
```

## Paired comparisons

Set the top-level `pairing` block for a fresh batch. Omit it or set it to
`null` for ordinary runs. The resolved batch YAML records the block. Each
member's resolved YAML can be used directly for replay.

- **Posture.** Both rollouts use one target, placement, task, velocity and
  rollout config. The second posture minimizes the task's smallest singular
  value among distinct valid candidates and must be strictly below the nominal
  value. Optional `pairing.min_sigma_drop_fraction` sets a minimum fractional drop
  from the nominal value. Optional `pairing.max_sigma_min` caps the candidate value
  in scaled task units. All configured thresholds must pass. The legacy
  `pairing.min_sigma_gap` is an absolute drop and defaults to 0.001 when neither
  new threshold is supplied. `sim.n_starts` fixes the nominal search budget.
  Optional `pairing.extra_ik_starts` continues the same seed stream for the
  alternative only. If the search yields only a nominal member, it can run and
  the missing member's start record contains its status and, when available,
  `lowest_distinct_candidate_sigma_min`. For PIC hold/damped pairs the nominal posture
  supplies the inertia-derived damping gain for both members. A relative
  decrease alone assigns no absolute singularity class.
- **Prescribed lock.** The reduced FR3 model bakes the requested hinge angle
  into its rigid body transform before IK. The planner checks candidates in
  both models, inserts that exact angle into the free arm's full vector and
  validates the initialized rigid-body orientation. The two starts have the
  same seven physical angles, with six movable coordinates on the locked arm.
- **Robot.** FR3 and UR5e solve their own IK for each shared world target.
  `batch.json` lists the valid IDs by member and their intersection.

`traj.npz:sigma_min_task` covers all N+1 measured states. `sigma_min_start`
and `sigma_min_run` in the metrics and run table are its first and smallest
values. Only movable columns and controlled rows enter the Jacobian. For
5D/6D, translation uses metres and angular rows are multiplied by
`sim.sigma_rotation_length_m` (0.1 m/rad in the example, default 1).
Numerically deficient row rank, including fewer columns than required rows,
gives zero. Historical servo solver and PIC translation diagnostics retain
their own fields. The posture summary compares complete paired runs with
matching settings. Goal success retains the experiment's final TCP distance
criterion. The angular error is logged independently.

The [Worm FR3 axis5 YAML](configs/pairing/worm_fr3_axis5.yaml) runs one
complete 20 s pair with the TCP force off. Its acceptance thresholds are
smoke-test values.

```bash
python -B main.py configs/pairing/worm_fr3_axis5.yaml --runs 1 --output results/worm-first-posture-pair
```

The other YAML examples are 4 ms smoke runs for
[CShape with UR5e in position mode](configs/pairing/cshape_ur5e_pos_smoke.yaml),
[GShape with FR3 in position mode](configs/pairing/gshape_fr3_pos_smoke.yaml),
and [GShape with UR5e in axis5 mode](configs/pairing/gshape_ur5e_axis5_smoke.yaml).

```bash
python -B main.py configs/pairing/cshape_ur5e_pos_smoke.yaml --runs 1 --output results/cshape-ur5e-pos-smoke
python -B main.py configs/pairing/gshape_fr3_pos_smoke.yaml --runs 1 --output results/gshape-fr3-pos-smoke
python -B main.py configs/pairing/gshape_ur5e_axis5_smoke.yaml --runs 1 --output results/gshape-ur5e-axis5-smoke
python -B -m unittest tests.test_starts.PosturePairSmokeTests tests.test_starts.PlacementSearchSmokeTests tests.test_starts.PostureDiagnosticsSmokeTests
```

## Kinematic placement search

Add `placement_search` to a copy of a run YAML and use the existing `--check`
entry point. Candidates use the existing planar `task` placement keys
(`center`, `plane`, `anchor`, `L_m`, `out_of_plane_offset_m`) or the 3D
`spatial` keys. An empty candidate tries the base placement.

```yaml
placement_search:
  min_sigma_min: 0.01  # Smoke-test value in scaled task units.
  waypoints: 101
  max_joint_step_rad: 0.25
  candidates:
    - {}
    - task: {center: [0.52, 0.0, 0.50]}
```

```bash
python -B main.py worm-placement.yaml --check --output results/worm-placement
```

The search uses the configured `task.start` and ideal path through `sim.T_max`.
It solves IK at uniformly spaced arc-length waypoints, using the previous
solution as the next seed. A candidate passes if all sampled poses satisfy
the start validity rules, the joint-step bound and the scaled σ minimum.
The result covers the sampled kinematic sequence. Fresh batches will still
draw their own starts. The first passing candidate is written as a runnable
`placement.yaml`. `placement_search.json` records all attempts up to that
candidate, with the minimum checked so far and the failure point where
available. An exhausted search returns 1 and records `no_placement_found`.
Without `--output`, the YAML goes to stdout and the report to stderr.

## Posture diagnostics

Set `diagnostics: true` in a run YAML to add columns to `runs.csv` and fields
to `metrics.json`. The task σ minimum time uses all saved states and the first
sample at the minimum. `task_rank_*` uses the numerical rank of the scaled
task Jacobian. PIC's `pic_projector_rank_*` comes from the recorded null-space
dimension over executed command intervals. The servo fields
`servo_dls_sigma_min_unscaled` and `servo_dls_lambda2` in `traj.npz` use the
unscaled solver Jacobian and index executed intervals.

Joint velocity peaks use measured states. Torque peaks and saturation
use executed intervals. `torque_saturation_*` measures commands against the
saved reporting limits. `actuator_saturation_steps` counts the actual PIC
clipping or the servo's native force-limit events. Existing tracking
metrics retain their definitions.

For archived runs, put `diagnostics: true` in an evaluation YAML and use
the existing aggregation command.

```bash
python -B -m evaluation.aggregate results/my_batch --evaluation diagnostics.yaml \
  --output results/my_batch_diagnostics/runs.csv
```

Archive diagnostics use the signals that were recorded. Servo DLS counts
and the unscaled minimum can come from the saved controller summary.
Fields that require newly logged signals are `NA` when those signals are
unavailable.
