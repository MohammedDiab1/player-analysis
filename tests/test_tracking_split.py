import pandas as pd
import pytest

pytest.importorskip("supervision")
pytest.importorskip("sports")

from player_analysis import tracking  # noqa: E402


def track(teams, xs):
    n = len(teams)
    return pd.DataFrame({"frame": range(n), "kind": "player", "track_id": 1, "team": teams,
                         "px_x": xs, "px_y": 500.0})


def test_track_is_split_when_the_shirt_changes_for_good():
    df = track([0] * 30 + [1] * 30, [100.0 + i for i in range(60)])
    out = tracking.split_tracks(df, 25.0, 1080)
    assert out["track_id"].nunique() == 2
    assert out.groupby("track_id")["team"].nunique().max() == 1


def test_one_wrong_colour_reading_does_not_split():
    teams = [0] * 60
    teams[20] = 1
    out = tracking.split_tracks(track(teams, [100.0 + i for i in range(60)]), 25.0, 1080)
    assert out["track_id"].nunique() == 1


def test_track_is_split_at_a_jump_across_the_picture():
    xs = [100.0 + i for i in range(30)] + [900.0 + i for i in range(30)]
    out = tracking.split_tracks(track([0] * 60, xs), 25.0, 1080)
    assert out["track_id"].nunique() == 2


def test_positions_between_analysed_frames_are_filled_in():
    df = pd.DataFrame({"frame": [0, 2, 4, 20], "kind": "player", "track_id": 1, "team": 0,
                       "x_m": [0.0, 2.0, 4.0, 20.0], "y_m": 5.0, "px_x": 0.0, "px_y": 0.0,
                       "confidence": 1.0, "interpolated": False})
    out = tracking.densify(df, 2).set_index("frame")
    assert list(out.index) == [0, 1, 2, 3, 4, 20]   # the long gap stays a gap
    assert out.loc[3, "x_m"] == 3.0 and bool(out.loc[3, "interpolated"])
