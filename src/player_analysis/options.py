"""Passing options for the player on the ball, and how good each one is.

For every team-mate we estimate
  safe    - chance the pass arrives (can a defender get to the ball's path
            before the ball does? is the receiver marked? how long is it?)
  threat  - how dangerous the receiver's position is (0-1, nearer goal = higher)
  score   - safe * threat  minus  (1 - safe) * danger if the ball is lost there

    player-analysis options --dir out/clip     (after `events`)

writes decisions.csv: each pass or lost ball, what was chosen, what was best.
"""

import argparse
import os

import numpy as np
import pandas as pd

BALL_SPEED = 15.0      # m/s, average for a ground pass
AIR_FROM_M = 32.0      # longer passes are lofted: only the landing can be cut out
AIR_SPEED = 18.0
REACTION_S = 0.25      # before a defender starts moving to intercept
DEFENDER_SPEED = 6.5   # m/s
REACH_M = 0.8          # a defender wins anything this close
LANE_SOFT_S = 0.25     # how sharply "defender gets there first" turns into risk
MARK_M = 1.0           # receiver with an opponent this close is tightly marked
LENGTH_M = 60.0        # long passes are less accurate
MIN_PASS_M = 3.0
SPACE_AHEAD_M = 10.0   # a through ball is aimed this far in front of the runner
RUNNER_SPEED = 7.0     # m/s, team-mate sprinting onto a through ball
SPACE_SKILL = 0.9      # passes into space are harder to weight correctly
CARRY_M = 7.0          # how far "carry forward" takes the ball
CARRY_SPEED = 5.0      # m/s with the ball at the feet
SHOT_RANGE_M = 25.0
SHOT_SPEED = 22.0
SHOT_BONUS = 1.15      # a clear shot is worth a bit more than keeping the ball there
THREAT_RANGE_M = 22.0  # threat falls off with this distance from goal
CLOSE_SCORE = 0.03     # chosen score this close to the best = good choice
MIN_SAFE_SHOWN = 0.25  # options less safe than this are not worth showing
PEOPLE = ["player", "goalkeeper"]


def threat(xy: np.ndarray, direction: int, pitch) -> np.ndarray:
    """0-1 danger of having the ball at xy for a team attacking in `direction`."""
    length, width = pitch
    goal = np.array([length if direction > 0 else 0.0, width / 2])
    d = xy - goal
    dist = np.hypot(d[..., 0], d[..., 1])
    central = np.abs(d[..., 0]) / np.maximum(dist, 1e-6)  # 1 = straight in front
    return np.exp(-dist / THREAT_RANGE_M) * (0.5 + 0.5 * central)


def attack_directions(df: pd.DataFrame) -> dict:
    """+1 = attacks towards larger x. The team sitting deeper defends that end."""
    p = df[df["kind"].isin(PEOPLE) & (df["team"] >= 0)]
    cx = p.groupby("team")["x_m"].mean()
    if len(cx) < 2:
        return {0: 1, 1: -1}
    first = 1 if cx[0] < cx[1] else -1
    return {0: first, 1: -first}


def snapshot(df: pd.DataFrame, frame: int, fps: float) -> pd.DataFrame:
    """Positions and velocities of everyone at one frame."""
    k = max(1, int(0.2 * fps))
    now = df[(df["frame"] == frame) & df["kind"].isin(PEOPLE) & (df["team"] >= 0)]
    now = now.dropna(subset=["x_m"]).set_index("track_id")
    then = df[df["frame"] == frame - k].set_index("track_id")
    then = then[~then.index.duplicated()].reindex(now.index)
    now = now.assign(
        vx=((now["x_m"] - then["x_m"]) * fps / k).fillna(0.0),
        vy=((now["y_m"] - then["y_m"]) * fps / k).fillna(0.0),
    )
    return now


def _lane(a, tgt, opp, o, ball_speed, lofted=True, stop_short=0.0):
    """Can a defender reach the ball's path before the ball? -> margin in seconds
    (negative = cut out), who the defender is, and where on the path."""
    length = float(np.linalg.norm(tgt - a))
    u = (tgt - a) / max(length, 1e-6)
    if lofted and length > AIR_FROM_M:
        s = np.arange(max(2.0, length - 6.0), length + 0.01, 1.0)
        t_ball = np.full(len(s), length / AIR_SPEED)
        total = length / AIR_SPEED
    else:
        s = np.arange(2.0, max(2.0, length - stop_short) + 0.01, 1.0)
        t_ball = s / ball_speed
        total = length / ball_speed
    if len(o) == 0 or len(s) == 0:
        return 9.0, dict(crit_def=-1, crit_frac=1.0, t_def_crit=9.0, t_ball_crit=0.0), total
    pts = a + u * s[:, None]
    d = np.linalg.norm(o[:, None, :] - pts[None, :, :], axis=2)
    t_def = REACTION_S + np.maximum(0.0, d - REACH_M) / DEFENDER_SPEED
    gap = t_def - t_ball[None, :]
    oi, si = np.unravel_index(int(gap.argmin()), gap.shape)
    crit = dict(crit_def=int(opp.index[oi]), crit_frac=float(s[si] / max(length, 1e-6)),
                t_def_crit=float(t_def[oi, si]), t_ball_crit=float(t_ball[si]))
    return float(gap[oi, si]), crit, total


def _sig(x, soft):
    return 1 / (1 + np.exp(-x / soft))


def pass_options(snap: pd.DataFrame, passer: int, direction: int,
                 pitch=(120.0, 70.0)) -> pd.DataFrame:
    """Everything the player on the ball could do, rated: a pass to feet or into
    space for each team-mate (the better of the two), carrying the ball forward,
    and shooting when in range. One row per option, best first."""
    if passer not in snap.index:
        return pd.DataFrame()
    me = snap.loc[passer]
    a = np.array([me.x_m, me.y_m])
    mates = snap[(snap["team"] == me.team) & (snap.index != passer)]
    opp = snap[snap["team"] != me.team]
    op = opp[["x_m", "y_m"]].to_numpy()
    o = op + opp[["vx", "vy"]].to_numpy() * REACTION_S
    fwd = np.array([float(direction), 0.0])
    here = float(threat(a, direction, pitch))

    # offside line: second-deepest opponent (deepest if the keeper is out of view)
    line = None
    if len(opp):
        xs = np.sort(opp["x_m"].to_numpy() * direction)[::-1]
        keeper_seen = (opp["kind"] == "goalkeeper").any()
        line = xs[1] if keeper_seen and len(xs) > 1 else xs[0]
    half = pitch[0] / 2 * direction

    def inside(p):
        return 1.0 <= p[0] <= pitch[0] - 1.0 and 1.0 <= p[1] <= pitch[1] - 1.0

    def row(kind, to_id, tgt, safe, crit, total, offside=False, value=None):
        gain = float(threat(tgt, direction, pitch)) if value is None else value
        risk = float(threat(tgt, -direction, pitch))
        length = float(np.linalg.norm(tgt - a))
        beats = int(((op[:, 0] * direction > a[0] * direction)
                     & (op[:, 0] * direction < tgt[0] * direction)).sum()) if len(op) else 0
        label = {"feet": "PASS", "space": "THROUGH BALL", "carry": "CARRY FORWARD",
                 "shot": "SHOOT"}[kind]
        if kind == "feet" and length > AIR_FROM_M:
            label = "SWITCH" if abs(tgt[1] - a[1]) > 0.4 * pitch[1] else "LONG BALL"
        return dict(
            to_id=int(to_id), kind=kind, label=label, tx=float(tgt[0]), ty=float(tgt[1]),
            length_m=length, safe=float(safe), threat=gain, beats=beats,
            forward_m=float((tgt[0] - a[0]) * direction), offside=offside,
            t_ball=float(total), **crit,
            score=-1.0 if offside else float(safe * gain - (1 - safe) * risk),
        )

    rows = []
    for rid, r in mates.iterrows():
        b = np.array([r.x_m, r.y_m])
        vb = np.array([r.vx, r.vy])
        offside = bool(
            line is not None and r.x_m * direction > max(line, me.x_m * direction)
            and r.x_m * direction > half
        )
        cands = []
        length = float(np.linalg.norm(b - a))
        if length >= MIN_PASS_M:  # to feet
            margin, crit, total = _lane(a, b, opp, o, BALL_SPEED)
            mark = float(np.linalg.norm(op - b, axis=1).min()) if len(op) else 99.0
            safe = (_sig(margin, LANE_SOFT_S) * (0.55 + 0.45 * _sig(mark - MARK_M, 1.0))
                    * np.exp(-(length / LENGTH_M) ** 2))
            cands.append(row("feet", rid, b, safe, crit, total, offside))
        # into space: in front of him, and where he is already running
        targets = [b + fwd * SPACE_AHEAD_M]
        if np.linalg.norm(vb) > 2.0 and vb[0] * direction > 0:
            targets.append(b + vb / np.linalg.norm(vb) * SPACE_AHEAD_M)
        for tgt in targets:
            if not inside(tgt) or np.linalg.norm(tgt - a) < MIN_PASS_M + 3:
                continue
            margin, crit, total = _lane(a, tgt, opp, o, BALL_SPEED, stop_short=3.0)
            t_run = float(np.linalg.norm(tgt - b)) / RUNNER_SPEED
            t_def = (REACTION_S + np.maximum(0.0, np.linalg.norm(o - tgt, axis=1) - REACH_M)
                     / DEFENDER_SPEED).min() if len(o) else 9.0
            length_t = float(np.linalg.norm(tgt - a))
            safe = (_sig(margin, LANE_SOFT_S) * _sig(t_def - t_run, 0.4) * SPACE_SKILL
                    * np.exp(-(length_t / LENGTH_M) ** 2))
            cands.append(row("space", rid, tgt, safe, crit, max(total, t_run), offside))
        if cands:
            rows.append(max(cands, key=lambda c: c["score"]))

    # carry the ball forward
    tgt = a + fwd * CARRY_M
    if inside(tgt):
        margin, crit, total = _lane(a, tgt, opp, o, CARRY_SPEED, lofted=False)
        rows.append(row("carry", -1, tgt, _sig(margin, LANE_SOFT_S) * 0.95, crit, total))

    # shoot
    goal = np.array([pitch[0] if direction > 0 else 0.0, pitch[1] / 2])
    if np.linalg.norm(goal - a) <= SHOT_RANGE_M:
        outfield = opp[opp["kind"] != "goalkeeper"]
        oo = outfield[["x_m", "y_m"]].to_numpy()
        margin, crit, total = _lane(a, goal, outfield, oo, SHOT_SPEED, lofted=False)
        rows.append(row("shot", -2, goal, _sig(margin, LANE_SOFT_S), crit, total,
                        value=min(1.0, SHOT_BONUS * here)))

    out = pd.DataFrame(rows)
    if out.empty:
        return out
    # an option nobody could complete is never the recommendation
    out["viable"] = (out["safe"] >= MIN_SAFE_SHOWN) & ~out["offside"]
    return out.sort_values(["viable", "score"], ascending=False).reset_index(drop=True)


def title(o) -> str:
    """Short name of an option, e.g. 'THROUGH BALL FOR #9'."""
    if o.kind in ("carry", "shot"):
        return o.label
    return f"{o.label} {'FOR' if o.kind == 'space' else 'TO'} #{int(o.to_id)}"


def judge(opts: pd.DataFrame, chosen_id) -> str:
    """best choice / good choice / better option available / lost the ball."""
    legal = opts[~opts["offside"]].reset_index(drop=True)
    hit = legal.index[legal["to_id"] == chosen_id] if chosen_id is not None else []
    if len(hit) == 0:
        return "lost the ball" if chosen_id is None else "good choice"
    rank = int(hit[0])
    if rank == 0:
        return "best choice"
    close = legal.loc[0, "score"] - legal.loc[rank, "score"] <= CLOSE_SCORE
    risky = (legal.loc[rank, "safe"] < MIN_SAFE_SHOWN
             and legal.loc[0, "safe"] > legal.loc[rank, "safe"] + 0.15)
    good = (rank == 1 or close) and not risky
    return "good choice" if good else "better option available"


def decision_frame(e, poss: pd.DataFrame, fps: float) -> int:
    """Frame to judge a decision at: just before the ball is released."""
    spell = poss[(poss["track_id"] == e.from_id) & (poss["end_frame"] == e.start_frame)]
    if spell.empty:
        return int(e.start_frame)
    return int(max(spell["start_frame"].iloc[0], e.start_frame - int(0.16 * fps)))


def decisions(df, ev, poss, fps, pitch=(120.0, 70.0)) -> pd.DataFrame:
    """For every pass or lost ball: the options just before release."""
    direction = attack_directions(df)
    rows = []
    for e in ev[ev["type"].isin(["pass", "turnover"])].itertuples():
        opts = pass_options(snapshot(df, decision_frame(e, poss, fps), fps),
                            e.from_id, direction[e.team], pitch)
        if opts.empty:
            continue
        best = opts.iloc[0]
        row = dict(frame=e.start_frame, time_s=e.start_s, player=e.from_id,
                   team=e.team, outcome=e.type, n_options=len(opts),
                   best_id=int(best.to_id), best_option=title(best), best_safe=best.safe,
                   best_threat=best.threat, best_score=best.score)
        chosen = opts[opts["to_id"] == e.to_id] if e.type == "pass" else opts.iloc[:0]
        if len(chosen):
            c = chosen.iloc[0]
            row.update(chosen_id=int(c.to_id), chosen_safe=c.safe,
                       chosen_threat=c.threat, chosen_score=c.score,
                       chosen_rank=int(chosen.index[0]) + 1,
                       verdict=judge(opts, e.to_id))
        else:
            row.update(verdict="lost the ball")
        rows.append(row)
    return pd.DataFrame(rows)


def read_pitch(d: str) -> tuple:
    """Real pitch size saved by `track` (default: full size)."""
    import json
    path = os.path.join(d, "meta.json")
    if os.path.exists(path):
        with open(path) as f:
            return tuple(json.load(f)["pitch"])
    return (120.0, 70.0)


def player_summary(dec: pd.DataFrame) -> pd.DataFrame:
    g = dec.groupby(["team", "player"])
    return pd.DataFrame({
        "decisions": g.size(),
        "good_choices": g["verdict"].agg(
            lambda s: s.isin(["best choice", "good choice"]).sum()),
        "better_available": g["verdict"].agg(
            lambda s: (s == "better option available").sum()),
        "lost_ball": g["verdict"].agg(lambda s: (s == "lost the ball").sum()),
    }).reset_index()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    a = ap.parse_args(argv)
    df = pd.read_csv(os.path.join(a.dir, "tracking_clean.csv"))
    ev = pd.read_csv(os.path.join(a.dir, "events.csv"))
    t = df.drop_duplicates("frame").sort_values("frame")
    fps = float(1 / np.median(np.diff(t["time_s"]) / np.diff(t["frame"])))
    poss = pd.read_csv(os.path.join(a.dir, "possession.csv"))
    dec = decisions(df, ev, poss, fps, read_pitch(a.dir))
    dec.to_csv(os.path.join(a.dir, "decisions.csv"), index=False, float_format="%.3f")
    cols = ["time_s", "player", "outcome", "chosen_id", "chosen_safe", "best_option",
            "best_safe", "chosen_rank", "verdict"]
    print(dec[[c for c in cols if c in dec]].round(2).to_string(index=False))
    print(player_summary(dec).to_string(index=False))


if __name__ == "__main__":
    main()
