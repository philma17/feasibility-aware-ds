# Robot gravity references and headroom smoke tests

The five JSON artifacts are for the unloaded arms. Each contains the MJCF
SHA-256, lock angles, active joint order and limits, MuJoCo version, search
results and a SHA-256 of its canonical JSON data. Reduced arms also record
the full FR3 source MJCF hash. The run manifest records the input file hash.

| Robot | Fixed angles [rad] | Artifact |
|---|---|---|
| FR3 | — | [FR3.json](FR3.json) |
| FR3_fixed_J3 | J3 = 0.0 | [FR3_fixed_J3.json](FR3_fixed_J3.json) |
| FR3_fixed_J6 | J6 = 1.57079 | [FR3_fixed_J6.json](FR3_fixed_J6.json) |
| FR3_fixed_J3_J7 | J3 = 0.0, J7 = −0.7853 | [FR3_fixed_J3_J7.json](FR3_fixed_J3_J7.json) |
| UR5e | — | [UR5e.json](UR5e.json) |

The offline command evaluates gravity at zero joint velocity and retains
samples with zero MuJoCo contacts under the same rule as `StartProblem`.
For each seed, 8,192 draws are a prefix of the 32,768 draws. Each joint's
three largest sampled magnitudes seed a bounded Powell search, followed
by local coordinate refinement. The artifact stores the largest feasible
value observed for each joint across all four trials. The command also
evaluates the nominal start and 20 indexed starts from each of
`worm_axis5_pic` and `five_obstacle_pic` for each arm. All 21 starts per
config and robot were available and passed the contact and angle checks.

```bash
python -B -c 'from tools.generate_gravity_artifacts import generate_gravity_artifacts; generate_gravity_artifacts()'
```

## Sensitivity to seed and sample count

The seed column compares seeds 527 and 1729 at 32,768 draws. The size
column takes the larger change between the two draw counts at either
seed. Each number is the largest absolute change across the active
joints in Nm. These are empirical maxima over the search, with no global
upper bound established.

| Robot | Sampled Δ seed [Nm] | Sampled Δ size [Nm] | Refined Δ seed [Nm] | Refined Δ size [Nm] |
|---|---:|---:|---:|---:|
| FR3 | 0.219 | 0.283 | 2.49e-13 | 5.68e-13 |
| FR3_fixed_J3 | 0.0508 | 0.0339 | 1.74e-13 | 2.63e-13 |
| FR3_fixed_J6 | 0.0432 | 0.243 | 6.89e-13 | 4.05e-13 |
| FR3_fixed_J3_J7 | 0.0177 | 0.0195 | 1.42e-14 | 3.55e-15 |
| UR5e | 0.0035 | 0.0548 | 2.01e-12 | 5.33e-15 |

## Joint maxima and configured start poses

Joint angles are in radians, in the active joint order shown in each
table. `Worm` and `Five` are the maxima over the 21 start poses per config.
The JSON files store the full precision and the start IDs for each maximum.

### FR3

| Joint | Nominal [Nm] | Worst observed [Nm] | Worst / nominal | Worm [Nm] | Five [Nm] | Pose of worst observed |
|---|---:|---:|---:|---:|---:|---|
| `fr3_joint1` | 87 | 0 | 0.00000% | 0 | 0 | `[2.435155, -0.008131, -0.367668, -0.130046, 0.539692, 2.095153, 1.003771]` |
| `fr3_joint2` | 87 | 52.1652 | 59.95995% | 11.4935 | 32.356 | `[0.861331, 1.352194, -0.010628, -0.5181, 1.449867, 1.968828, -1.404896]` |
| `fr3_joint3` | 87 | 26.9152 | 30.93696% | 0.428912 | 0.202482 | `[0.718961, -1.570796, 1.566103, -1.870302, 1.441757, 1.968835, -1.40492]` |
| `fr3_joint4` | 87 | 20.0401 | 23.03464% | 19.7466 | 19.5831 | `[1.53109, 0.080598, 0, -1.789709, 1.457683, 1.968825, -1.404889]` |
| `fr3_joint5` | 12 | 2.01283 | 16.77361% | 0.788634 | 0.810851 | `[-0.450718, 0.044469, 1.043367, -1.548404, -1.15859, 3.505526, -1.565649]` |
| `fr3_joint6` | 12 | 1.78155 | 14.84628% | 1.663 | 1.51561 | `[0.736121, 0.908706, 1.542192, -2.177668, -1.012757, 2.311463, -1.08791]` |
| `fr3_joint7` | 12 | 0.0599223 | 0.49935% | 4.32016e-13 | 0.00380363 | `[1.331675, 1.452213, 1.484809, -1.318324, 1.127202, 3.078198, 1.062031]` |

### FR3_fixed_J3

| Joint | Nominal [Nm] | Worst observed [Nm] | Worst / nominal | Worm [Nm] | Five [Nm] | Pose of worst observed |
|---|---:|---:|---:|---:|---:|---|
| `fr3_joint1` | 87 | 0 | 0.00000% | 0 | 0 | `[0.114725, 0.164938, -1.235852, 0.221767, 0.589457, 1.551273]` |
| `fr3_joint2` | 87 | 52.165 | 59.95981% | 11.4929 | 32.3608 | `[0.684722, 1.352206, -0.518102, 1.457683, 1.968825, -1.404889]` |
| `fr3_joint4` | 87 | 20.0401 | 23.03464% | 19.7472 | 19.5832 | `[1.087516, 0.715711, -1.154597, 1.457683, 1.968825, -1.404889]` |
| `fr3_joint5` | 12 | 2.01283 | 16.77361% | 0.788633 | 0.810811 | `[0.984589, 0.568816, -1.00198, -1.120168, 3.505526, -1.565649]` |
| `fr3_joint6` | 12 | 1.78155 | 14.84628% | 1.663 | 1.51561 | `[0.664746, 1.293284, -2.314784, 0, 3.970661, -1.08791]` |
| `fr3_joint7` | 12 | 0.0599223 | 0.49935% | 6.97188e-13 | 0.00380434 | `[0.656142, -1.383372, -0.801445, -1.292631, 4.533655, 1.039728]` |

### FR3_fixed_J6

| Joint | Nominal [Nm] | Worst observed [Nm] | Worst / nominal | Worm [Nm] | Five [Nm] | Pose of worst observed |
|---|---:|---:|---:|---:|---:|---|
| `fr3_joint1` | 87 | 0 | 0.00000% | 0 | 0 | `[0.114725, 0.164938, 0.707704, -1.482836, -2.670428, 1.551273]` |
| `fr3_joint2` | 87 | 52.1093 | 59.89573% | 10.1897 | 31.4561 | `[0.484951, 1.352194, -0.010747, -0.528206, 2.166265, -1.345526]` |
| `fr3_joint3` | 87 | 26.8593 | 30.87275% | 15.7923 | 23.0637 | `[1.107611, 1.570796, 1.565995, -1.880407, 2.158154, -1.345546]` |
| `fr3_joint4` | 87 | 19.9843 | 22.97042% | 14.1386 | 0.568869 | `[0.015191, 0.156665, 0, -1.723748, 2.173914, -1.34552]` |
| `fr3_joint5` | 12 | 1.08661 | 9.05507% | 0.831244 | 0.830861 | `[0.618437, 0.950049, 0.368732, -0.654017, 0.282241, -2.658702]` |
| `fr3_joint7` | 12 | 0.0599223 | 0.49935% | 1.66301e-13 | 0.0133541 | `[0.683426, 1.407213, 1.037523, -1.505192, 0.226027, 1.541807]` |

### FR3_fixed_J3_J7

| Joint | Nominal [Nm] | Worst observed [Nm] | Worst / nominal | Worm [Nm] | Five [Nm] | Pose of worst observed |
|---|---:|---:|---:|---:|---:|---|
| `fr3_joint1` | 87 | 0 | 0.00000% | 0 | 0 | `[-0.086331, 1.293558, -0.469431, 1.206347, 2.926028]` |
| `fr3_joint2` | 87 | 52.1546 | 59.94781% | 11.4929 | 32.3608 | `[0.672352, 1.352206, -0.516408, 1.445149, 1.972379]` |
| `fr3_joint4` | 87 | 20.0297 | 23.02264% | 19.7472 | 19.5832 | `[0.544858, 1.186154, -0.682459, 1.445148, 1.972379]` |
| `fr3_joint5` | 12 | 1.99686 | 16.64052% | 0.788633 | 0.810811 | `[0.642808, 0.144718, -1.426078, -1.141452, 3.504728]` |
| `fr3_joint6` | 12 | 1.77901 | 14.82507% | 1.663 | 1.51561 | `[-1.107971, 0.578058, -2.561228, 0.000003, 3.502422]` |

### UR5e

| Joint | Nominal [Nm] | Worst observed [Nm] | Worst / nominal | Worm [Nm] | Five [Nm] | Pose of worst observed |
|---|---:|---:|---:|---:|---:|---|
| `shoulder_pan_joint` | 150 | 0 | 0.00000% | 0 | 0 | `[0.248504, 0.564424, 0.766454, 0.484443, -5.833468, 3.194881]` |
| `shoulder_lift_joint` | 150 | 53.7981 | 35.86541% | 6.19622 | 24.1817 | `[-2.250934, 3.141593, 0, -1.467626, 1.570796, 6.283189]` |
| `elbow_joint` | 150 | 15.8646 | 10.57641% | 15.8255 | 15.8627 | `[-3.31665, -1.414184, 1.414184, -1.467626, 1.570796, 6.283189]` |
| `wrist_1_joint` | 28 | 1.38853 | 4.95905% | 1.38115 | 1.38675 | `[1.468708, -3.347576, 0.377155, 1.296454, 4.712389, 6.283069]` |
| `wrist_2_joint` | 28 | 0.143001 | 0.51072% | 4.44089e-16 | 0.0709501 | `[-3.523002, -3.839141, 1.025811, 1.242534, 0, 6.283176]` |
| `wrist_3_joint` | 28 | 6.66134e-16 | 0.00000% | 1.18329e-30 | 1.66533e-16 | `[-2.848561, -3.212296, -0.332807, -1.254466, 5.936857, -6.211128]` |

## Smoke-test results

The reference replay ran on `bf6d11f6ecafa5eb387a2a367086120ce8dd922e` with
Python 3.14.4, MuJoCo 3.17.0, NumPy 2.5.4 and SciPy 1.18.1. The same
saved `start_001` and 4 ms duration were used after the changes. `cmp`
confirmed identical trajectory archives with SHA-256
`b41b8eba53bfb4f21849e214517e5dfc285de4315adde62db3b4030641bc1cc9`.
The six saved nominal FR3 and UR5e start rows checked also matched before
and after, as did a freshly planned nominal FR3/UR5e pair.

```bash
replay_after=$(mktemp -d)
python -B main.py configs/worm_axis5_pic.yaml --set sim.T_max=0.004 \
  --start-list results/verified-starts/batch/starts.json --start-id start_001 \
  --output "${replay_after}/replay"
printf '%s  %s\n' \
  b41b8eba53bfb4f21849e214517e5dfc285de4315adde62db3b4030641bc1cc9 \
  "${replay_after}/replay/traj.npz" | sha256sum --check
```

For each hold, PIC used the effective plant gravity, `k=0`, 5% margin,
zero initial joint velocity, and 5 s at 1 ms. Dry friction followed the
plant defaults. DS drive, orientation control, and null-space damping
were disabled. The worst pose is the artifact pose of the joint with the highest observed
`|gravity torque| / nominal torque`. Drift is the maximum distance from
the initial TCP. Saturation is the largest fraction of clipped control
intervals on any joint. The fraction of intervals with any joint
saturated was also zero in every trial.

| Robot | Home drift [mm] | Worst pose drift [mm] | Home saturation | Worst pose saturation |
|---|---:|---:|---:|---:|
| FR3 | 0 | 0 | 0% | 0% |
| FR3_fixed_J3 | 0 | 0 | 0% | 0% |
| FR3_fixed_J6 | 0 | 0 | 0% | 0% |
| FR3_fixed_J3_J7 | 0 | 0 | 0% | 0% |
| UR5e | 0 | 0 | 0% | 0% |

The low-limit smoke test produced `statisch nicht haltbar` both for
selection and replay, with the original joint angles and no trajectory.
Excessive holding torque, simultaneous scale and headroom, incompatible
lock angles, and a changed artifact hash were rejected before stepping.
