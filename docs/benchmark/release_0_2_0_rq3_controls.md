# Guard, escape, and pedestrian delay in the 0.2.0 campaign

Two addenda specify the additional runs for the [0.2.0 parent campaign][parent].
Bind both to the same frozen parent configuration before launch. The parent
campaign file, corrected scenario matrix, time limits and sealed evaluation
seed set are owned by the main campaign. The final file paths were unavailable
when these addenda were written. `parent.campaign_config` records the pending
binding. The `inherit` list names the fields to take from that file, including
the scenario and seed references. Both use the parent seeds within the allowed
evaluation range of 4001–4600. The addenda are planning inputs. The launch
needs a resolved configuration and runtime for each set of arms.

## Guard and escape arms

Use a paired two-by-two design for the continuous hybrid v4 controller, which
samples candidate actions and can reject unsafe ones. Keep its parent planner
config, drive and observation settings fixed. The guard rejects candidates
that violate the study's collision, clearance and braking rules. The escape
bundle enables four switches for motion near static obstacles or through tight
corridors. The switches and arm names come from the
[original development inputs][development]. The [evaluation rerun][eval]
already used 0.0.8 evaluation seeds on the old plant. This rerun measures the
same interventions on the 0.2.0 plant and its new seed blocks.

| Arm | Hard guard | Escape bundle | At 30 seeds | At 125 seeds |
| --- | --- | --- | ---: | ---: |
| `G0E0` | Off | Off | 1,470 | 6,125 |
| `G0E1` | Off | On | 1,470 | 6,125 |
| `G1E0` | On | Off | 1,470 | 6,125 |
| `G1E1` | On | On | 1,470 | 6,125 |
| `no_robot` | Absent | Absent | 1,470 | 6,125 |
| **Total** | | | **7,350** | **30,625** |

Each arm uses every scenario and seed from the parent campaign. The table uses
the [proposed 49 scenarios][roster] and one drive configuration. The final cost
is five times the number of scenario/seed/drive combinations. The four-arm
factorial costs 5,880 or 24,500 episodes. The control is shared across
robot-present arms. Budget all four factorial arms. A main `G1E1` row can
replace an addendum row only when its applied config, provenance and required
pedestrian traces match. This would save one arm's episodes.

Use the static constriction, portal and crowding-control groups from the
[development group file][groups] for the primary reading. Map renamed scenarios
to the same group before the run and record each changed scenario. Treat
additional scenarios and the full-matrix contrast as descriptive. For each
outcome, average the guard-on minus guard-off difference over both escape
settings, and average the escape-on minus escape-off difference over both
states of the guard. Also report differences at each setting and the
interaction `G1E1 − G1E0 − G0E1 + G0E0`. Give each scenario in a group equal
weight. Use the paired percentile procedure from the earlier evaluation
protocol, with 10,000 resamples of whole seeds and pointwise 95% intervals.

Collision-free completion is the primary outcome. Under the [earlier rule][eval-rule],
an absolute effect of at least five percentage points with an interval excluding
zero qualifies in a confinement group. Qualifying effects in opposite directions
across the two confinement groups rule out a confinement-specific reading.
The crowding-control point effect must be smaller in magnitude than every
qualifying confinement effect. Read collision share, typed contact counts and
timeout alongside success. Smaller or inconclusive effects stay inconclusive
under this rule. The contrasts estimate effects of the two bundles within this
controller. An individual switch effect would require its own comparison.

[Guard addendum][guard-config]. The current planner config loader ignores
unknown fields. The `ablation_disable_hard_guard` field is present in the
[0.0.8 treatment patch][runtime], which was built for the 0.0.8 plant. The 0.2.0
runtime must bind the same switch to the specified rejections and record the
applied guard and escape states. Confirm this before allowing a guard-off run.

## Pedestrian delay control

Pair a robot-present run and a no-robot run at the same scenario and seed.
Check pedestrian IDs, routes, initial positions and velocities, spawn or wait
times, model settings and the random streams that belong to the crowd. The
control must continue with zero robots in the simulation. The same wall and
pedestrian rules apply in both runs. Follow the [earlier passage study][crossing]
in using a fixed common observation window and reporting who can finish in the
control. Its diagnostic helper parked the robot far outside the map. The
[robot-free crowd environment][crowd] is available and needs a binding to the
same episode inputs as the robot run. The proposed release measure uses the
end of an authored pedestrian route and the parent scenario's time limit.

For pedestrians who finish their routes without a robot by that limit, subtract
their control time from their first completion time with the robot. Use the
limit for an unfinished route in the robot-present run. This gives a lower
bound on delay for an unfinished route. Report the fractions that finish in
the control and that are blocked in the robot run, along with the number of
matched pedestrians. A run with no eligible pedestrian contributes no delay
value. Average over eligible pedestrians within each scenario/seed, then over
supported scenarios within each seed. Resample complete seed blocks for the
paired interval. With this weighting, changes in the set of scenarios with
eligible pedestrians must be visible in the support counts. Use zero as the
reference. Positive delay means longer travel with the robot. An interval
spanning zero leaves the direction unresolved for this suite.

Use the same post-termination policy in each robot-present arm. Following the
earlier passage study, remove a successful robot and hold a failed robot where
it stopped until the common limit. Delay includes the effect of a stopped robot.
The control has no success, collision or time-to-goal value for a robot. The
[no-robot addendum][control-config] specifies the pairing, observation window
and default reading. Its acquisition must record matched pedestrian IDs and
route completion times on both sides. The live release benchmark runner does
not supply these matched control rows through its campaign YAML.

## Cost and launch check

Per-arm SPEEDUP timing for these controls was unavailable. The 0.0.8 archive
records 1,440 continuous hybrid v4 episodes and 12.93 summed hours of episode
wall time (`wall_time_sec`, 32.32 s per episode on average). Using that value
as a proxy gives an **unmeasured estimate** of 13.2 worker-hours per factorial
arm at 30 seeds or 55.0 at 125. Across the four arms that is 52.8 or 220.0
worker-hours before launch or recording overhead. Guard-off termination times
can differ. The no-robot arm is **unmeasured** at both sizes. Each additional
second of mean work per episode for that arm adds 1,470 or 6,125 worker-seconds,
respectively. These sums do not predict elapsed scheduling time.

Before acquisition, bind the final parent paths and their hashes. Rehearse on
the frozen commit and the target environment using an available cluster node.
Stop before the first episode and verify the planned identities, effective guard
and escape settings, robot absence, matched crowd inputs, and the trajectory
recording window. Refuse missing or duplicate slots, an unbound treatment,
fallback or degraded execution, and inconsistent pairing. Keep learned planners
as trained. They are outside the factorial and may use the same control if
paired inputs and traces are available.

[parent]: https://github.com/ll7/robot_sf_ll7/issues/10648
[roster]: https://github.com/ll7/robot_sf_ll7/issues/10646
[development]: ../context/guard_escape_ablation/README.md
[groups]: ../context/guard_escape_ablation/inputs/groups.yaml
[eval]: ../context/evidence/issue_10534_10535_rsfeval1_2026-12-02/payload/handoff.md
[eval-rule]: ../context/evidence/issue_10534_10535_rsfeval1_2026-12-02/payload/PREREGISTRATION.md
[guard-config]: ../../configs/benchmarks/releases/benchmark_data_release_0_2_0_rq3_ablation.yaml
[control-config]: ../../configs/benchmarks/releases/benchmark_data_release_0_2_0_no_robot.yaml
[runtime]: ../context/evidence/issue_10534_10535_rsfeval1_2026-12-02/payload/guard-ablation.patch.gz
[crossing]: ../context/guard_crossing_pedestrians/README.md
[crowd]: ../../robot_sf/gym_env/environment_factory.py
