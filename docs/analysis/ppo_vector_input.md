# Fault sheet for the PPO benchmark input

**Requirement.** Refuse an incompatible policy before the first run. A
diagnostic that substitutes goal seeking must identify the substitution in
each record.

**Cause — likely.** The bundled checkpoint loaded. The old vector path passed
the observation object straight to prediction. Prediction failed and the
returned command equaled the goal command. Calling the vector encoder alone
could not solve the mismatch. With five neighbors it supplies 14 values, two
each for relative goal and velocity and ten for pedestrian offsets. Both
bundled archives declare a dictionary containing three frames of
`drive_state` (3 by 5) and `rays` (3 by 272). Successful loading rules out
missing weights. The original prediction error was caught inside the adapter,
so this evidence does not isolate which incompatible input failed first.

## Practice

Adopt the observation-space check used by Stable-Baselines3 in
`stable_baselines3.common.utils.check_for_correct_spaces`. Compare the
loaded space type and vector shape at initialization.

Skip a second checkpoint parser because the existing worker can inspect
the actual policy before simulation.

## Repair and checks

The classic runner initializes PPO in its isolated worker before opening the
output. A mismatch escapes the step retry handler. A matching vector policy
now receives the encoded array. The map runner checks the policy at admission
and requires SocNav fields for the vector adapter.

**Refusal and fallback — proven for the example matrix.** The prediction was
that changing only `fallback_to_goal` would switch refusal to recorded goal
seeking. With the bundled `configs/baselines/ppo.yaml`, the CLI exited with
code 2, named both input layouts and created no results file. With the flag
set to true, the same three short development cases each recorded
`algorithm_metadata.status` as `fallback` and `fallback_reason` as
`observation_space_mismatch`. Zero worker errors rule out the runner's
emergency stop. Treat those rows as diagnostics.

## Configuration review

- Before the repair, only `ppo.yaml` among 33 PPO and guarded PPO files in
  `configs/baselines` and `configs/algos` selected vector input. The other
  32 selected dictionary input and explicitly set their fallback policy.
  The 85 direct PPO config references in the YAML audit resolved to 18
  dictionary configs. The remaining declarations included inline settings,
  a search candidate, history, compatibility tables and probes.
- Omitting a config also selects the incompatible default. The quickstart
  no longer calls the benchmark. It drives with the bundled policy and the
  LiDAR scans that the policy reads.
  The LiDAR contract smoke test and the synthetic interaction fixture make
  no trained-policy claims.
- The interaction physics probe for issue 4207 relied on implicit fallback.
  Both its PPO arms now request the diagnostic explicitly. **Proven for
  the two short map checks.** The sensor-fusion input lacked pedestrian
  radius. Changing only the producer to `socnav_state` let both arms write
  labeled records, as predicted. A missing model would not be fixed by
  switching the producer. Strict map profiles still reject fallback.
- The main ten use no PPO adapter. The separate 0.2.0 PPO configurations
  use dictionary input. No study configuration changed. This audit checks
  the vector mismatch and does not certify every external checkpoint,
  dictionary field, normalization rule or action convention.

## What is still accepted

Dictionary input is not checked before the first run. The adapter fills every
input that the caller does not supply with a default value inside the
declared range and leaves the status at `ok`. The debug log gives their number
and names up to six of them per dictionary. An input that is supplied with an
incompatible size still fails during prediction. This behavior was introduced on purpose for checkpoints that declare
more inputs than a runner offers ([#3704](https://github.com/ll7/robot_sf_ll7/issues/3704)),
and a test fixes it. With `obs_mode: dict` the bundled weights therefore run
in the benchmark command without any of their two inputs. Such rows say
nothing about the policy. A refusal needs a decision, per checkpoint, which
missing inputs are tolerable.
