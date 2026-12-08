import pandas as pd
import pytest

pytest.importorskip("cv2")
pytest.importorskip("supervision")

from player_analysis import player  # noqa: E402


def track(fps, speed, n=50):
    return pd.DataFrame({"frame": range(n), "x_m": [i * speed / fps for i in range(n)],
                         "y_m": 20.0, "px_x": 100.0, "px_y": 500.0})


def test_distance_matches_a_steady_run(fps):
    me = player.movement(track(fps, 4.0), fps)
    assert me["dist"].iloc[-1] == pytest.approx(49 * 4.0 / fps, rel=0.05)


def test_tracking_jump_is_not_counted_as_running(fps):
    t = track(fps, 4.0)
    t.loc[25:, "x_m"] += 30.0
    me = player.movement(t, fps)
    assert me["dist"].iloc[-1] < 49 * 4.0 / fps + 1.0


def test_click_chooses_the_nearest_player():
    df = pd.DataFrame({"frame": 0, "kind": "player", "track_id": [1, 2],
                       "px_x": [300.0, 900.0], "px_y": [600.0, 600.0]})
    assert player.nearest_player(df, 0, 905, 560, 1080) == 2
    assert player.nearest_player(df, 0, 600, 100, 1080) is None


def test_moments_merge_spells_close_together(fps):
    spells = pd.DataFrame({"start_frame": [100, 130], "end_frame": [110, 140]})
    made = pd.DataFrame(columns=["start_frame", "end_frame"])
    assert len(player.moments({"spells": spells, "made": made}, fps, 1000)) == 1
