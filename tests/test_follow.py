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


def test_assessment_figures_do_the_arithmetic():
    from player_analysis import coach

    meta = {"fps": 30.0, "format": 7, "position": "left winger", "player": "Sam",
            "movement": {"followed_s": 120, "distance_m": 200, "fastest_kmh": 20,
                         "pace": [{"label": "standing / walking", "share": 0.7},
                                  {"label": "jogging", "share": 0.2},
                                  {"label": "running", "share": 0.07},
                                  {"label": "sprinting", "share": 0.03}], "runs": {}}}
    board = {"attack": -1, "directed": True, "pitch_from": "goals",
             "zones": {"lanes": [0.2, 0.7, 0.1], "thirds": [0.3, 0.4, 0.3]},
             "runs": [{"from": [0, 0], "to": [-10, 1], "length_m": 10.0},     # with the attack
                      {"from": [0, 0], "to": [6, 0], "length_m": 6.0},        # back
                      {"from": [0, 0], "to": [1, 8], "length_m": 8.0}]}       # across
    moments = [{"frame": 300, "outcome": "good pass", "decision": None, "result": None,
                "options": {"pressure_m": 4.0, "teammates": 5, "free": 2}},
               {"frame": 900, "outcome": "not a touch", "options": None},
               {"frame": 1800, "outcome": None, "options": None}]
    f = coach.facts(meta, board, moments)
    assert f["movement"]["distance_per_minute_m"] == 100.0
    assert f["movement"]["seconds_running_or_sprinting"] == 12
    assert f["movement"]["run_directions"] == {"forward": 1, "back toward own goal": 1,
                                               "across the pitch": 1}
    assert f["movement"]["run_distance_m"] == 24 and f["movement"]["longest_run_m"] == 10
    assert f["position"]["percent_of_time_across_the_pitch"]["centre_channel"] == 70
    bare = coach.facts(meta, {**board, "zones": None}, moments)
    assert any("could not be measured" in r for r in bare["reliability"])
    assert bare["position"]["percent_of_time_across_the_pitch"] is None
    assert [m["time"] for m in f["moments_on_the_ball"]] == ["0:10", "1:00"]
    assert f["on_the_ball_summary"]["good_passes"] == 1
    assert f["on_the_ball_summary"]["moments_tagged_by_coach"] == 1
    assert "Sam" not in str(f)          # the name is never sent


def test_assessment_layout_is_made_safe():
    import pytest

    from player_analysis import coach

    got = coach.tidy({"headline": "Busy and quick.", "physical": 3, "attributes": "fast",
                      "moments_to_review": [{"time": "1:26"}, "x"],
                      "plan": [{"when": "Week 1", "minutes": 15}]})
    assert got["physical"] == "" and got["attributes"] == []
    assert got["moments_to_review"] == [{"time": "1:26", "why": ""}]
    assert got["plan"][0]["minutes"] == "15" and got["plan"][0]["drill"] == ""
    with pytest.raises(RuntimeError):
        coach.tidy({"headline": ""})


def test_pitch_from_lines():
    import numpy as np

    from player_analysis.sideline import fit_lines
    turn = np.array([[np.cos(0.4), -np.sin(0.4)], [np.sin(0.4), np.cos(0.4)]])

    def place(*pts):     # a 30 x 20 m pitch, turned and moved; camera side is y = 0
        return [turn @ np.array(p, float) + [5, 12] for p in pts]
    lines = {"own_line": place((0, 3), (0, 15)), "attack_line": place((30, 16), (30, 2)),
             "near_line": place((4, 0), (25, 0))}
    got = fit_lines(lines, 7, 20)
    assert abs(got["length"] - 30) < 1e-6 and abs(got["width"] - 20) < 1e-6
    assert np.allclose(got["centre"], place((15, 10))[0]) and np.allclose(got["axis"], turn[:, 0])
    assert abs(fit_lines({**lines, "far_line": place((3, 24), (20, 24))})["width"] - 24) < 1e-6
    assert fit_lines({"own_line": lines["own_line"]}) is None


def test_camera_ground_and_back():
    import numpy as np

    from player_analysis import camera

    def turned(pan, tilt):          # camera axes in the world: pan about up, then tilt down
        cp, sp, ct, st = np.cos(pan), np.sin(pan), np.cos(tilt), np.sin(tilt)
        tilt_m = np.array([[1, 0, 0], [0, ct, st], [0, -st, ct]])
        pan_m = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
        return pan_m @ tilt_m
    turn = np.array([turned(0.0, 0.15), turned(-0.5, 0.2)])
    cam = camera.Camera(2400, np.einsum("ij,njk->nik", turn[0].T, turn),
                        turn[0].T @ np.array([0.0, -1.0, 0.0]), 3.0, (1920, 1080), [True, True])
    spots = np.array([[3.0, 30.0], [-8.0, 22.0], [10.0, 45.0]])
    for f in (0, 1):
        p = (cam.to_picture(1.5)[f] @ np.column_stack([spots, np.ones(3)]).T).T
        back = cam.ground(p[:, 0] / p[:, 2], p[:, 1] / p[:, 2], f, 1.5)
        assert np.allclose(back, spots, atol=1e-6)
    assert np.isnan(cam.ground(960, 10, 0, 1.5)).all()      # the sky is not the ground
    # a camera thought to be 10% too high and tilted wrongly is put right by a painted circle
    ang = np.linspace(0, 2 * np.pi, 10, endpoint=False)
    ring = np.column_stack([2 + 9.15 * np.cos(ang), 40 + 9.15 * np.sin(ang), np.ones(10)])
    p = (cam.to_picture(1.5)[0] @ ring.T).T
    marks = [{"frame": 0, "x": a / c, "y": b / c, "kind": "circle"} for a, b, c in p]
    t1 = np.cross(cam.up, [0.0, 0.0, 1.0])
    off = cam.up + 0.012 * np.cross(cam.up, t1 / np.linalg.norm(t1))
    wrong = camera.Camera(2400, cam.turn, off / np.linalg.norm(off), 3.3, (1920, 1080),
                          [True, True])
    assert np.abs(wrong.ground(960, 700, 0, 1.5) - cam.ground(960, 700, 0, 1.5)).max() > 0.7
    fixed = camera.refine(wrong, marks, 1.5)
    assert np.abs(fixed.ground(960, 700, 0, 1.5) - cam.ground(960, 700, 0, 1.5)).max() < 0.3
