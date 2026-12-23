# robot-sf

[← Back to Documentation Index](./README.md)

## SIM VIEW

### Scene colors and markers

Edit the RGB roles in [colors.py](../robot_sf/render/colors.py) and regenerate the
display or export. Plots and web exports derive their hex values from the same
tuples. Blue identifies the robot, orange identifies pedestrians, and near-black
identifies walls. Gray marks context and events whose partner is unknown.
Contact follows the recorded partner. A boundary or static obstacle counts as a
wall. A nearby pedestrian alone does not establish contact.

A filled square marks a start and an open square marks a goal. Bodies and
starts share a light tint of the outline color. Robot routes use long dashes
and pedestrian routes use short dashes. A ring marks an
intermediate target. Dashed paths show plans and solid paths show recorded motion.
The live view remembers the start only if it saw step zero. A trace ending without
a recorded arrival need not have reached a goal.

To render an older recording with its original colors and shapes, use the same
override argument on the live view or interactive playback.

```python
from robot_sf.render.colors import LEGACY_COLORS
from robot_sf.render.sim_view import SimulationView

view = SimulationView(color_overrides=LEGACY_COLORS)
```

A partial dictionary still overrides individual colors. The separate
`presentation-flat` preset and optional sprite artwork keep their own appearance.

### Image observations

`RobotEnvWithImage` passes its view to `ImageSensor` through
`init_collision_and_sensors_with_image`. The sensor requests an offscreen legacy
frame before the first render. It reads that frame through Pygame, then resizes
and normalizes it as before. `ImageSensorFusion` supplies the result as
`obs["image"]`. The second drawing pass does not step the environment, move
the camera, process input or append video frames. Views without an image sensor
paint once. The numeric occupancy and lidar data are independent of their overlays.

Color overrides stay part of the image observation, as before the shared
palette, for the roles in `SENSOR_OVERRIDE_ROLES`. Overrides of other roles,
such as the lidar or the planned path, only change the display.

The built-in planners and training code do not sample the display colors.
An external consumer of a screenshot, video or `rgb_array` render sees the
display palette. Use the image observation for the original sensor pixels.

### Where scenes are drawn

The following inventory records the previous defaults. Paths start under
`robot_sf/` unless they explicitly name another top-level directory.

| Drawing code | Previous colors |
| --- | --- |
| `render/sim_view.py` | Navy robot, red pedestrians, purple ego pedestrian, green-black walls, green plan and goal ring, pink lidar, yellow and red occupancy cells. The complete RGB values are in `LEGACY_COLORS`. |
| `render/interactive_playback.py` | Bright blue, light red and magenta trails. JSONL playback, frame export, recording and `benchmark/full_classic/render_sim_view.py` use the live view. |
| `fast-pysf/pysocialforce/sim_view.py` | Red pedestrians, blue routes and green-black walls. A standalone installation without Robot SF keeps these defaults. |
| `nav/occupancy_grid.py`, `nav/map_config.py` | Yellow, red, blue and peach overlays. Black obstacle polygons. |
| `maps/map_visualizer.py` | Yellow and orange robot zones, blue route, lime and green pedestrian zones, red route, black walls, purple points of interest. |
| `maps/osm_background_renderer.py`, `maps/osm_zones_editor.py` | Gray buildings, blue water, yellow streets, blue and green zones, red routes. Editing handles and validation warnings retain their tool colors. |
| `planner/visualization.py`, `planner/classic_global_planner.py`, `nav/adversarial_route_generation.py` | Slate walls, blue path, green and red endpoints, gold waypoints. Classic grids used red, blue, pink and a purple path. Candidate routes were gray and black. |
| `render/review_scene.py`, `render/review_overlays.py` | Matplotlib blue and orange discs, cyan paths, yellow clearance and event markers. |
| `render/threejs_viewer.py`, `render/trace_viewer.py`, `render/review_panels.py` | The JavaScript in `render/web_assets/` used green robots, blue or amber pedestrians, red or slate walls and dark backgrounds. Exports now include the palette. |
| `benchmark/visualization.py`, `benchmark/full_classic/videos.py` | Yellow robot, green trail and red people on charcoal. Classic videos used a blue trail and red dot. |
| `benchmark/episode_replay_figure.py`, `scripts/tools/render_trace_scene_figure.py` | Blue robot, red people, green start, red end and multicolor pedestrian trails. Gold clearance and crimson collision marks. `adversarial/replay_gallery.py` supplies the recorded contact partner. |
| `benchmark/trace_scene_figure.py`, `scripts/repro/butterfly_hinge_figure_proto.py`, `scripts/repro/butterfly_trace_to_video_proto.py` | Ink robot, six pedestrian colors or orange focus, gray context, green goal and red minimum gap. Video strips used blue, green, orange and red. |
| `benchmark/case_publication_figure.py`, `benchmark/rq3_v0_2_0_trajectories.py`, `benchmark/case_dossier_figure.py` | Blue robot, red or magenta pedestrians, purple, green and orange intervention symbols. Dossiers also used blue and vermilion to distinguish runs. |
| `benchmark/trajectory_panels.py`, `analysis_workbench/trace_dossier_renderer.py` | Blue paths, green starts, red terminals, gray dashed pedestrian tracks with orange or cycling samples. |
| `benchmark/scenario_thumbnails.py`, `benchmark/multi_planner_overlay.py`, `benchmark/campaign/campaign_atlas.py` | Blue agents, gray obstacles. Planner-specific colors with gray people. Gray ensemble paths with red outliers and a green medoid. |
| `data_analysis/plot_dataset.py`, `plot_npc_trajectory.py`, `recording_analysis.py` | Random or cycling pedestrian colors, green starts, red ends and red density samples. |
| `examples/advanced/` demos 12, 19, 21, 23, 24 and 25 | Blue robot, red people, green goal, cycling planner colors, hot occupancy scale, cyan queries, red buffers, yellow waypoints and green/red endpoints. |
| `examples/plotting/plot_micro_pedestrian_scene.py` and `paper_figures/build_{runtime_scene_panels,observation_grid_figure,svg_scenario_overview}.py` | Blue robot, red people, green target, yellow occupancy, green-black or gray walls. The SVG overview also offered the source map colors. |
| `scripts/tools/preview_scenario_trajectories.py` | Cycling pedestrian or seed colors and gray walls. |
| `scripts/validation/` issue 5149 demo and video helpers | Blue and orange pedestrian flows, red door guides and black walls. |
| `scripts/dev/generate_quickstart_notebooks.py`, `notebooks/03_visualize_trace.ipynb` | Muted blue robot, orange pedestrians, green start and red end. |

Two evidence scripts keep their earlier colors because recorded results pin
their source checksums: `scripts/analysis/narrow_doorway_crash_vs_wait_issue_9545.py`
and `scripts/validation/build_issue_5149_emergent_phenomena_campaign.py`.

[SVG maps](SVG_MAP_EDITOR.md#colors) use the same palette. The map styling
tool writes separate copies for inputs with frozen checksums. The overview
accepts `--style original` to show the source file as drawn. Existing
recordings, imported backgrounds and third-party imagery retain their pixels.
Quantitative heatmaps, metric dashboards, controller-state keys and editing
controls use their own scales because their colors encode values or tools.

**See also**: [Environment Setup](./ENVIRONMENT.md) for environment configuration, and [demo videos](./video/) for rendered examples.

### Key Events

Multiple key shortcuts are implemented:

- **Arrow keys**: Move camera
- **CTRL + Arrow keys**: Move fast
- **ALT + Arrow keys**: Move slow
- **+**: Scale up
- **-**: Scale down
- **r**: Reset view
- **f**: Focus Robot
- **p**: Focus Pedestrian
- **h**: Display help
- **t**: Toggle text display
- **q**: Display information: none -> robot -> pedestrian if present -> none -> ...
