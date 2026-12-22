"""Check the marks a reader uses to tell starts from ends in pedestrian trajectory plots."""

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.colors import to_hex

from robot_sf.data_analysis import plot_dataset, plot_npc_trajectory

ORANGE = "#d9781a"
LIGHT_ORANGE = "#f1cca8"


@pytest.fixture
def positions():
    """One pedestrian that reaches its goal at x=2 and respawns at x=10."""
    x = np.array([0.0, 1.0, 2.0, 10.0, 11.0, 12.0])
    return np.stack((x, np.ones_like(x)), axis=1)[:, None, :]


@pytest.fixture
def axes(monkeypatch):
    """Keep the figure open instead of writing it below the source tree."""
    for module in (plot_dataset, plot_npc_trajectory):
        monkeypatch.setattr(module, "save_plot", lambda *_args, **_kwargs: None)
    yield lambda: plt.gcf().axes[0]
    plt.close("all")


@pytest.mark.parametrize(
    "plot",
    [
        plot_npc_trajectory.plot_single_splitted_traj,
        plot_npc_trajectory.plot_all_splitted_traj,
        plot_npc_trajectory.subplot_single_splitted_traj_acc,
    ],
)
def test_respawn_splits_the_track_into_marked_segments(plot, positions, axes):
    """Each segment starts with a filled square, ends with a cross and skips the respawn jump."""
    plot(positions)
    ax = axes()

    assert [line.get_xdata().tolist() for line in ax.lines] == [[0, 1, 2], [10, 11, 12]]
    assert {to_hex(line.get_color()) for line in ax.lines} == {ORANGE}
    starts, ends = ax.collections[::2], ax.collections[1::2]
    assert [mark.get_offsets()[0].tolist() for mark in starts] == [[0, 1], [10, 1]]
    assert [mark.get_offsets()[0].tolist() for mark in ends] == [[2, 1], [12, 1]]
    assert {to_hex(mark.get_facecolor()[0]) for mark in starts} == {LIGHT_ORANGE}
    assert {to_hex(mark.get_edgecolor()[0]) for mark in [*starts, *ends]} == {ORANGE}


def test_all_positions_share_the_pedestrian_color(positions, axes):
    """The dataset overview draws every recorded position in one color."""
    plot_dataset.plot_all_npc_ped_positions(positions)
    (points,) = axes().collections
    assert points.get_offsets().tolist() == positions[:, 0].tolist()
    assert {to_hex(color) for color in points.get_facecolor()} == {ORANGE}
