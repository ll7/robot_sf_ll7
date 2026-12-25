# Pedestrian wall force and contact in the 0.2.0 candidate

Use `configs/scenarios/classic_interactions_francis2023_foundation_wall_v1.yaml`
to select the candidate on the versioned release scenario set. Set
`simulation_config.obstacle_force_law` to `moussaid_2010_nearest_v1` to select the
alternative pair. Select the original release scenario file to replay 0.0.8.
The direct selector `legacy_v1` resolves to `legacy_shifted_gradient_v1`.

Both candidate pairs use acceleration (a\exp(-d/0.10)\) along the unit vector
from the nearest wall point to the pedestrian centre, with distance (d) in
metres. Average directions from distinct tied points, and use zero at exact
coincidence. The register supplies the full acceleration amplitude in m/s².
The 2009 pair uses 3 m/s² and constant 1.3 m/s desired speed. The 2010 pair uses
10 m/s² and a normal desired speed with mean 1.3 m/s and standard deviation
0.2 m/s, subject to the existing [0, 3] m/s clipping. [Moussaïd et al. 2009,
p. 2757 after Eq. 4.2](https://doi.org/10.1098/rspb.2009.0405) · [Moussaïd et
al. 2010, p. 6, Model and Simulation Design](https://doi.org/10.1371/journal.pone.0010047)

The `desired_speed_mean` and `desired_speed_std` fields set the desired speed of
ordinary walkers. The profile also selects the foundation speed model: each
pedestrian's desired speed, speed cap (1.3 x the desired speed) and initial speed
are separate values, and a scripted actor's `speed_m_s` is its desired speed. See
`docs/release/0.2.0/pedestrian_speed_model.md`.

The candidate uses a nominal radius of 0.28 m for spawning, pedestrian forces and contact.
To vary the body radius in a campaign, set `scenario_overrides.simulation_config.ped_radius`.
The scenario loader applies this value after the wall profile supplies its defaults. The simulator
uses the same radius for contact and forces and records it in the wall profile metadata.
D-008 `projection_v2` corrects each capped velocity before integration, with
three passes and an emergency solve. It excludes the robot and preserves
held pedestrians. Generated starts clear other pedestrians and static geometry.
A route group waits for a new spawn attempt when its start zone is occupied.
Authored start poses must already admit the body footprints. The episode's
effective-physics record includes emergency steps and their flag, unresolved
constraints and deferred respawns. Infeasible contact raises an error at the
affected step.

Place a door fixture's terminal goal in line of sight along a free route
more than one body radius plus the arrival tolerance past the far face.
At radius 0.28 m and tolerance 0.20 m the goal must be more than 0.48 m past
that face. This lets the whole body clear the doorway before arrival.
