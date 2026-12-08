import numpy as np
import pandas as pd
import pytest

FPS = 25.0


def rows(frame, kind, track_id, team, x, y):
    return dict(frame=frame, time_s=frame / FPS, kind=kind, track_id=track_id, team=team,
                x_m=x, y_m=y, px_x=0.0, px_y=0.0, confidence=1.0, interpolated=False)


@pytest.fixture
def fps():
    return FPS


@pytest.fixture
def passing_clip():
    """Team 0: #1 holds the ball for a second, passes 20 m to #2, who holds it.
    An opponent (#9) stands well away from the ball's path."""
    out = []
    for f in range(100):
        out.append(rows(f, "player", 1, 0, 30.0, 30.0))
        out.append(rows(f, "player", 2, 0, 50.0, 30.0))
        out.append(rows(f, "player", 9, 1, 40.0, 55.0))
        if f < 30:
            bx = 30.3
        elif f < 55:
            bx = 30.3 + (49.7 - 30.3) * (f - 30) / 25
        else:
            bx = 49.7
        out.append(rows(f, "ball", -1, -1, bx, 30.0))
    return pd.DataFrame(out)


@pytest.fixture
def snap():
    """Player 1 on the ball, attacking towards +x on a 120 x 70 pitch."""
    def make(players):
        df = pd.DataFrame(players, columns=["track_id", "team", "x_m", "y_m"])
        return df.assign(kind="player", vx=0.0, vy=0.0).set_index("track_id")
    return make


@pytest.fixture
def rng():
    return np.random.default_rng(0)
