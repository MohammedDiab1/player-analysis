import numpy as np
import pandas as pd
import pytest

pytest.importorskip("supervision")
pytest.importorskip("sports")

from player_analysis import follow  # noqa: E402

RED, BLUE = [120.0, 180, 160], [90.0, 130, 90]


def person(frame, tid, x, colour):
    feat = colour * 3 + [200.0, 128, 128]
    return [frame, tid, x, 400.0, x + 40, 500.0, 0.9, *feat]


def people(rows):
    cols = ["frame", "track_id", "x0", "y0", "x1", "y1", "conf", *follow.FEATS]
    return follow.People(pd.DataFrame(rows, columns=cols))


def test_follows_through_a_change_of_track_number():
    rows = [person(f, 1, 100 + f, RED) for f in range(40)]
    rows += [person(f, 2, 100 + f, RED) for f in range(50, 90)]   # same player, new number
    rows += [person(f, 3, 900.0, BLUE) for f in range(90)]
    p = people(rows)
    path = follow.follow(p, [{"frame": 5, "row": p.at(5, 125, 450)}], 30.0)
    assert {int(p.tid[r]) for r in path.values()} == {1, 2}


def test_leaves_a_track_that_turns_into_someone_else():
    rows = [person(f, 1, 100 + f, RED if f < 40 else BLUE) for f in range(90)]
    p = people(rows)
    path = follow.follow(p, [{"frame": 5, "row": p.at(5, 125, 450)}], 30.0)
    assert max(path) < 40


def test_click_outside_everyone_marks_nobody():
    p = people([person(0, 1, 100.0, RED)])
    assert p.at(0, 1500, 100) is None
    assert np.isclose(follow.colour_gap(p.feat[0], p.feat[0]), 0)


def test_options_free_and_blocked():
    import numpy as np

    from player_analysis import sideline

    me = np.array([0.0, 0.0])
    own = np.array([[10.0, 0.0], [0.0, 10.0], [-8.0, 0.0]])
    opp = np.array([[5.0, 0.5], [0.5, 11.0]])       # one in a passing lane, one marking
    found, pressure = sideline.options(me, own, opp, attack=np.array([1.0, 0.0]))
    assert [o["free"] for o in found] == [False, False, True]
    assert found[0]["ahead_m"] == 10.0 and found[2]["ahead_m"] == -8.0
    assert round(pressure, 1) == 5.0


def test_pink_bib_rule():
    import numpy as np

    from player_analysis import sideline

    tops = np.array([[212, 146, 120], [166, 180, 154], [245, 118, 164], [170, 144, 80]])
    assert sideline.pink_bib(tops).tolist() == [True, False, False, False]
