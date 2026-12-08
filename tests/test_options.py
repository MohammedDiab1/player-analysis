from player_analysis import options


def test_open_team_mate_is_safer_than_a_marked_one(snap):
    s = snap([(1, 0, 40, 35), (2, 0, 55, 25), (3, 0, 55, 45), (9, 1, 54.5, 45)])
    opts = options.pass_options(s, 1, 1).set_index("to_id")
    assert opts.loc[2, "safe"] > opts.loc[3, "safe"]


def test_defender_in_the_lane_makes_a_pass_unsafe(snap):
    s = snap([(1, 0, 40, 35), (2, 0, 60, 35), (9, 1, 50, 35)])
    blocked = options.pass_options(s, 1, 1)
    s = snap([(1, 0, 40, 35), (2, 0, 60, 35), (9, 1, 50, 60)])
    clear = options.pass_options(s, 1, 1)

    def feet(o):
        return o[(o["to_id"] == 2)].iloc[0]

    assert feet(clear)["safe"] > feet(blocked)["safe"]


def test_offside_team_mate_is_never_recommended(snap):
    # 3 is beyond the last defender; 2 is level with the ball
    s = snap([(1, 0, 60, 35), (2, 0, 62, 20), (3, 0, 100, 35),
              (8, 1, 85, 30), (9, 1, 86, 40)])
    opts = options.pass_options(s, 1, 1)
    assert bool(opts[opts["to_id"] == 3].iloc[0]["offside"])
    assert opts.iloc[0]["to_id"] != 3


def test_threat_grows_towards_the_goal_being_attacked():
    import numpy as np
    xy = np.array([[30.0, 35.0], [100.0, 35.0]])
    right = options.threat(xy, 1, (120, 70))
    left = options.threat(xy, -1, (120, 70))
    assert right[1] > right[0] and left[0] > left[1]


def test_verdict_for_the_top_option_is_best_choice(snap):
    s = snap([(1, 0, 40, 35), (2, 0, 55, 25), (3, 0, 55, 45), (9, 1, 54.5, 45)])
    opts = options.pass_options(s, 1, 1)
    assert options.judge(opts, opts.iloc[0]["to_id"]) == "best choice"
