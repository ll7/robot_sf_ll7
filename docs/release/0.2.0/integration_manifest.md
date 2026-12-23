# Historical integration record for the 0.2.0 foundation

This log describes intermediate revisions. Its recording fixtures and
planner bindings reflect those revisions. For the source release, use the
[campaign guide](release_notes.md) and [plant register](plant_register.md).

This round started from `1e98d5f27b5040b000d5f61c3e7441eeb3c272a8`, the shared tip of
`main` and `dev/foundation-0.2.0` at intake. The short-lived integration branch keeps each
pull request's commits and tests the combined tree locally. The final pull request into
`main` is the hosted CI run for this batch.

All supplied head and base values matched GitHub at intake. #10680 then advanced from
`65a329b9ecd043a62d1eaab43b8dbb00481a3f3a` to `eb5fec89d9c09fe2023c4c5eb755aa121f0c4660`.
The branch uses the newer head in the original merge order.

| Pull request | Head | Disposition | Conflict resolution |
| --- | --- | --- | --- |
| #10676 | `27c6a02e6cb4d240c782a1c4ebd08af9538fcc17` | Merged in `a695d6266` | Git merged cleanly. The merge retains four frozen 0.0.8 planner files and puts the proposed world-bound versions in four new 0.2.0 configs. |
| #10686 | `72473ebd9afc8deb51ad3373c18d179f0ff5ec46` | Merged in `347b00c5e` | None. |
| #10687 | `ef4e13a3f759dd15e7b752c6d1ca5524e27ab0d9` | Merged in `83051095e` | `CHANGELOG.md` retains both changes. `sim_config.py` retains frozen wall rounding and the two speed selectors with their constructor order. |
| #10689 | `dd446c82ed9cb842a810f71de67b1de448d48089` | Merged in `24bd150d1` | `CHANGELOG.md` retains the matrix and prior entries. `f1d9d4a03` binds the matrix to the foundation doorway and refreshes the resolved matrix digests. |
| #10674 | `0f7098451188ecbfa21583dc6fa9af7bf49d5f59` | Merged in `12f70859e` | `test_campaign_horizon_compatibility.py` and `test_scheduled_campaign_compatibility.py` assert the plant and observation fields before comparing historical payloads. |
| #10679 | `6cb36347296c1066fd74c2776709948b1b017834` | Merged in `a9a6a6cd0` | None after #10674. |
| #10688 | `222913d7dc991f7accaaa1c1ecdcba4809d103af` | Merged in `1eafd07da` | `risk_dwa.py` binds footprint and reverse range. `socnav_social_force.py` keeps the radius and coordinate conversion imports. |
| #10690 | `d1731677e8fdafcf6a2f46f484d87da12d986fb9` | Merged in `d8cc02cde` | `limited_reverse.md` documents the canonical switch and the newly reverse-capable adapters. The map runner and scenario loader keep radius validation, reverse binding and signed metrics. The evidence registry baseline was regenerated with the same per-file finding counts. |
| #10552 | `25c814aacf20a873cc27576507e22fbc37c6611a` | Merged in `0f5d8c8f9` | `map_runner_episode.py` carries both the reset environment and the decision timing samples. |
| #10683 | `f56f052be282d888300906b82a56c463b3391968` | Merged in `d80360161` | `map_runner_episode.py` keeps signed speeds, strict radius validation, contact mass, drive limits and trace recording. The ecosystem contract and digest were regenerated from the merged schema. |
| #10685 | `278aae9c2c06732881499178ad72ca3e1153f32b` | Merged in `031f06c81` | `effective_physics.py` records both desired speeds and the robot force law. `sim_config.py` keeps the speed and force selectors. |
| #10680 | `eb5fec89d9c09fe2023c4c5eb755aa121f0c4660` | Merged in `a82187e30` | None. `0d6d0234b` selects the four world-bound presets for campaigns using the foundation plant. |
| #10705 | `f7f4d81288fb9b4c05f4a76e98427f9c26affe70` | Skipped | The lane reported `BLOCKED_EXTERNAL`. |
| #10706 | `0f298fb653da194208cb88c8f93fd0b3b55f99a9` | Merged in `13b185e5c` | None. The pull request records byte parity on 36 development episode rows after excluding timing, run identity and provenance locations. |

## Integration changes

- `20ba5204d` pins the doorway configuration identity and full trace after the observation
  change. A before-and-after comparison found identical physical state at 107 steps. The
  trace differs in four pedestrian visibility fields.
- `92da6c5da` pins the new characterization row. With decision timing disabled, the
  serialized row matched the integrated parent byte for byte.
- `14b89e58e` resolves the robot radius before both native and gzip-only tracing. The
  regression asserts the configured radius in the compressed sidecar and in its frames.
- `f63518a13` uses the 0.45 m foundation radius in the recording fixtures and supplies a
  valid radius so the invalid-mass cases reach the intended validation.
- `45626dd4d` compares the two robot force laws inside the inverse-cubic activation range
  and checks that the legacy force is zero outside it.
- `f1d9d4a03` connects the 0.2.0 matrix to the authored 0.80 m doorway and retains the
  fail-closed check for a changed exemption.
- `0d6d0234b` binds the new planner presets to the foundation campaigns. The 0.0.8
  plant comparator uses its historical presets.
- `6f835e9a1` re-pins the full doorway trace after adding signed forward speed. The
  remaining fields match the already verified 107-step trace byte for byte.
- `4fd3e0180` pins the force rollback against the same foundation speed model in the
  pre-force parent. Those trajectories match byte for byte. The original 0.0.8 replay
  digest still applies when the historical selectors are used.
- `0c5aca12e` keeps the merged runner and settings within the existing lint limits.
- `45ac9c08a` audits the historical and foundation presets against their respective plants.
  The historical observation and drive fixtures explicitly use the 1.0 m body.
- `497c18f22` restores the shared Hybrid v4 base used by the frozen 0.0.8 slots.
  Their freeze test now hashes the live base after checking its bytes against the recorded
  revision. In the 0.2.0 campaign, the bound simulator supplies the radius.
- `dcd1a5377` keeps the predictive-braking pair's exact checksum for the shared frozen
  base. The comparison test passes with the same digest recorded at intake.
- `a7cdb05d7` keeps the MPPI byte-equivalence tests on their original explicit symmetric
  limits and binds the test planner to its robot geometry. The foundation default also
  exercises the scalar braking rollout.

## Round 3

This round started from `f4b7503434122d7356d29561dec181b79398b97b`. Each merge keeps the
commit named by the independent `MERGE` verdict. The maintainer ruling on #10629 defers
the behaviour receipt and its independent replay to the final PR and waives domain
approval for integration into dev.

| Pull request | Reviewed SHA | Live SHA at integration | Disposition | Conflict resolution |
| --- | --- | --- | --- | --- |
| #10705 | `c172716dc0be01aa246cd4d0fdb05bb87974a136` | `c172716dc0be01aa246cd4d0fdb05bb87974a136` | Merged in `b80e01108`, including the #10684 release ORCA preset. | None. |
| #10709 | `e6e13661c73f496bd5e135991f1fd1faa0c52ab7` | `e6e13661c73f496bd5e135991f1fd1faa0c52ab7` | Merged in `3bd77e31d`. | None. |
| #10710 | `ecb5ed9c71f2a0bf4c5c5607819d097f656b7e24` | `ecb5ed9c71f2a0bf4c5c5607819d097f656b7e24` | Merged in `c518eba6f`. | None. |
| #10599 | `36889abb3687492e8eb46bff9924330fd8adea38` | `36889abb3687492e8eb46bff9924330fd8adea38` | Merged from its reviewed main-based SHA in `2c94ce129`. | `sim_config.py` preserves frozen wall rounding, the pedestrian speed model and arm, the robot force law and opt-in reset heading. `2c94ce129` keeps the merged constructor ordering and both configuration identity contributions. |

`208b80aa1` requires the speed-spread case to pass the same world-radius assertions as the
other campaign arms. #10709 fixed the world load error that #10705 had marked as an
expected failure.

`10483cc17` pins the stationary-pedestrian command introduced through #10705 for each
ORCA backend. The heuristic tests explicitly select the Python solver.

`1d9a3926c` verifies #10710's resumed job order and compares the four banked rows byte
for byte at their original positions. Only the two missing episodes are dispatched.
