import pandas as pd

from player_analysis import events


def test_pass_between_team_mates_is_detected(passing_clip, fps):
    _, poss, ev, _ = events.analyse(passing_clip, fps)
    assert list(poss["track_id"]) == [1, 2]
    assert len(ev) == 1
    e = ev.iloc[0]
    assert (e.type, e.from_id, e.to_id) == ("pass", 1, 2)
    assert 17 < e.length_m < 22


def test_ball_won_by_opponent_is_a_turnover(passing_clip, fps):
    clip = passing_clip.copy()
    clip.loc[clip["track_id"] == 2, "team"] = 1
    _, _, ev, _ = events.analyse(clip, fps)
    assert list(ev["type"]) == ["turnover"]


def test_ball_outlier_is_removed(passing_clip, fps):
    clip = passing_clip.copy()
    bad = (clip["kind"] == "ball") & (clip["frame"] == 10)
    clip.loc[bad, ["x_m", "y_m"]] = [100.0, 5.0]
    ball = events.clean(clip, fps).query("kind == 'ball'").set_index("frame")
    assert abs(ball.loc[10, "x_m"] - 30.3) < 1.0


def test_broken_track_is_joined(fps):
    """One player walking in a line, whose track id changes after a short gap."""
    out = []
    for f in range(100):
        if 40 <= f < 50:
            continue
        out.append(dict(frame=f, time_s=f / fps, kind="player", team=0,
                        track_id=1 if f < 40 else 7, x_m=20 + f * 0.1, y_m=30.0))
    joined = events.relink_tracks(pd.DataFrame(out), fps)
    assert joined["track_id"].nunique() == 1
