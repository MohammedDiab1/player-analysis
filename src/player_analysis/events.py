"""Clean a tracking.csv and derive possession, passes and per-player stats.

    player-analysis events --tracking out/clip/tracking.csv

Writes next to the input: tracking_clean.csv, possession.csv, events.csv,
players.csv and analysis.txt.
"""

import argparse
import os

import numpy as np
import pandas as pd

# --- tunables (seconds / metres, independent of frame rate) ---
PLAYER_MEDIAN_S = 0.2      # median filter: removes single-frame spikes
PLAYER_MEAN_S = 0.4        # mean filter: removes homography jitter
BALL_OUTLIER_M = 6.0       # max distance from the local median track
BALL_MAX_SPEED = 40.0      # m/s; faster steps are false detections
BALL_MAX_GAP_S = 0.5       # interpolate ball gaps up to this long
CONTROL_RADIUS_M = 1.5     # ball closer than this to a player = under control
CONTROL_MIN_S = 0.12       # ...for at least this long
SAME_PLAYER_GAP_S = 1.5    # merge two touches by one player (a dribble)
PASS_MIN_M = 3.0           # shorter exchanges are scrambles, not passes
TOUCH_DV = 6.0             # m/s change in ball velocity that counts as a touch
TOUCH_FREE_S = 1.0         # spells this long count even without a velocity change
NICK_MAX_S = 0.3           # opponent spell this short between two spells of the
                           # other team is a failed challenge or noise
ADJACENT_S = 0.2           # "the instant another spell ends", for the rule above
KEEP_MARGIN_M = 0.8        # a challenger must be this much closer to take over
TOUCH_WINDOW_S = 0.16      # ball velocity is compared this long before and after
KINK_DV = 10.0             # m/s change in ball velocity that must be a touch
KINK_RADIUS_M = 3.0        # ...credited to a player within this distance
KINK_BENEFIT_M = 2.0       # ...preferring the team in possession by this margin
KINK_CLEAR_S = 0.4         # ...unless a normal spell is this close in time
RESTART_GAP_S = 4.0        # nobody on the ball this long = stoppage, not an event
RESTART_LOST_S = 1.0       # ...or the ball unseen this long (out of play)
RELINK_MAX_GAP_S = 10.0    # a broken track can resume at most this much later
RELINK_BASE_M = 2.0        # allowed distance between the two pieces: base
RELINK_SPEED = 5.0         # ...plus this many metres per second of gap
RELINK_MAX_M = 15.0        # ...but never more than this
FILL_GAP_S = 1.5           # a relinked track's hole this short is filled in
MIN_TRACK_S = 0.4          # shorter leftover tracks are dropped as false detections
PEOPLE = ["player", "goalkeeper"]


def odd(n: float) -> int:
    n = max(1, int(round(n)))
    return n if n % 2 else n + 1


def relink_tracks(df: pd.DataFrame, fps: float) -> pd.DataFrame:
    """Join pieces of a broken track so one person keeps one id.

    A piece that ends is matched to a piece of the same team that starts later
    and close enough to where the first one stopped; ties are settled by
    minimising total distance.
    """
    from scipy.optimize import linear_sum_assignment

    d = df[df["x_m"].notna()].sort_values("frame")
    k = max(1, int(0.2 * fps))
    g = d.groupby("track_id")
    t = pd.DataFrame({
        "start": g["frame"].min(), "end": g["frame"].max(),
        "sx": g["x_m"].apply(lambda s: s.head(k).median()),
        "sy": g["y_m"].apply(lambda s: s.head(k).median()),
        "ex": g["x_m"].apply(lambda s: s.tail(k).median()),
        "ey": g["y_m"].apply(lambda s: s.tail(k).median()),
        "team": g["team"].first(),
        "ref": g["kind"].agg(lambda s: (s == "referee").mean() > 0.5),
    })
    gap = (t["start"].to_numpy()[None, :] - t["end"].to_numpy()[:, None]) / fps
    dist = np.hypot(t["sx"].to_numpy()[None, :] - t["ex"].to_numpy()[:, None],
                    t["sy"].to_numpy()[None, :] - t["ey"].to_numpy()[:, None])
    reach = np.minimum(RELINK_BASE_M + RELINK_SPEED * gap, RELINK_MAX_M)
    ok = (
        (gap > 0) & (gap <= RELINK_MAX_GAP_S) & (dist <= reach)
        & (t["team"].to_numpy()[None, :] == t["team"].to_numpy()[:, None])
        & (t["ref"].to_numpy()[None, :] == t["ref"].to_numpy()[:, None])
    )
    big = 1e6
    rows, cols = linear_sum_assignment(np.where(ok, dist + 0.1 * gap, big))
    ids = t.index.to_numpy()
    parent = {ids[c]: ids[r] for r, c in zip(rows, cols) if ok[r, c]}

    def root(i):
        while i in parent:
            i = parent[i]
        return i

    df = df.copy()
    df["track_id"] = df["track_id"].map(lambda i: root(i))
    df = df.drop_duplicates(["frame", "track_id"])
    size = df.groupby("track_id")["frame"].transform("size")
    return df[size >= MIN_TRACK_S * fps]


def fill_track_gaps(df: pd.DataFrame, fps: float) -> pd.DataFrame:
    """Give a player a position while he is briefly hidden (e.g. behind an
    opponent in a duel): straight line between where he vanished and reappeared."""
    limit = int(FILL_GAP_S * fps)
    num = [c for c in ["x_m", "y_m", "px_x", "px_y"] if c in df]
    out = []
    for tid, g in df.groupby("track_id"):
        g = g.drop_duplicates("frame").set_index("frame").sort_index()
        full = g.reindex(range(g.index.min(), g.index.max() + 1))
        missing = full["track_id"].isna()
        if missing.any():
            gap_len = missing.groupby((~missing).cumsum()).transform("sum")
            full[num] = full[num].interpolate(limit_area="inside")
            other = [c for c in full.columns if c not in num]
            full[other] = full[other].ffill()
            full.loc[missing, "interpolated"] = True
            full = full[~missing | (gap_len <= limit)]
        out.append(full.reset_index().rename(columns={"index": "frame"}))
    out = pd.concat(out, ignore_index=True)
    for c in ("track_id", "team"):
        out[c] = out[c].astype(int)
    out["interpolated"] = out["interpolated"].astype(bool)
    return out


def smooth_players(df: pd.DataFrame, fps: float) -> pd.DataFrame:
    med, mean = odd(PLAYER_MEDIAN_S * fps), odd(PLAYER_MEAN_S * fps)
    df = df.sort_values(["track_id", "frame"]).copy()
    g = df.groupby("track_id")[["x_m", "y_m"]]
    sm = g.rolling(med, center=True, min_periods=1).median()
    sm = sm.groupby(level=0).rolling(mean, center=True, min_periods=1).mean()
    df[["x_m", "y_m"]] = sm.to_numpy()
    return df


def clean_ball(ball: pd.DataFrame, n_frames: int, fps: float) -> pd.DataFrame:
    cols = [c for c in ["x_m", "y_m", "px_x", "px_y"] if c in ball]
    b = ball[~ball["interpolated"]].set_index("frame")[cols]
    b = b[b["x_m"].notna()]
    # 1. points far from the local median path are false detections
    med = b[["x_m", "y_m"]].rolling(7, center=True, min_periods=3).median()
    b = b[np.hypot(b.x_m - med.x_m, b.y_m - med.y_m) <= BALL_OUTLIER_M]
    # 2. impossible speeds: drop the later point, repeat until stable
    for _ in range(5):
        dt = np.diff(b.index.to_numpy()) / fps
        speed = np.hypot(np.diff(b.x_m), np.diff(b.y_m)) / dt
        bad = np.where(speed > BALL_MAX_SPEED)[0] + 1
        if len(bad) == 0:
            break
        b = b.drop(b.index[bad])
    detected = b.index
    # 3. fill short gaps only
    limit = int(BALL_MAX_GAP_S * fps)
    full = b.reindex(range(n_frames))
    missing = full["x_m"].isna()
    gap_len = missing.groupby((~missing).cumsum()).transform("sum")
    full = full.interpolate(limit_area="inside")
    full = full[~missing | (gap_len <= limit)].dropna(subset=["x_m"])
    full[["x_m", "y_m"]] = (
        full[["x_m", "y_m"]].rolling(3, center=True, min_periods=1).median()
    )
    out = full.reset_index().rename(columns={"index": "frame"})
    out["interpolated"] = ~out["frame"].isin(detected)
    return out.assign(kind="ball", track_id=-1, team=-1)


def clean(df: pd.DataFrame, fps: float) -> pd.DataFrame:
    n_frames = int(df["frame"].max()) + 1
    people = relink_tracks(df[df["kind"] != "ball"], fps)
    people = smooth_players(fill_track_gaps(people, fps), fps)
    ball = clean_ball(df[df["kind"] == "ball"], n_frames, fps)
    out = pd.concat([people, ball], ignore_index=True)
    out["time_s"] = out["frame"] / fps
    cols = [c for c in df.columns if c in out]
    return out[cols].sort_values(["frame", "kind", "track_id"]).reset_index(drop=True)


def add_deflections(runs, f, dist, dv, ids, team_of, fps):
    """Touches the distance test misses: the ball changes direction sharply with
    a player nearby but never measured as close (a duel, a hidden ball, a ball
    in the air). When both teams are about equally near, the team that had the
    ball gets the benefit of the doubt."""
    if KINK_DV <= 0 or not runs:
        return runs
    clear = int(KINK_CLEAR_S * fps)
    busy = np.zeros(len(f), dtype=bool)
    for _, a, b in runs:
        busy[max(0, a - clear):b + clear + 1] = True
    cand = np.where((dv >= KINK_DV) & ~busy)[0]
    extra = []
    for i in cand[np.argsort(-dv[cand])]:
        if any(abs(i - j) <= clear for j, _ in extra):
            continue
        d = dist[max(0, i - 2):i + 3].min(axis=0)
        near = np.where(d <= KINK_RADIUS_M)[0]
        if len(near) == 0:
            continue
        prev = [r for r in runs if r[2] < i]
        if not prev:
            continue  # nothing known about possession yet: cannot judge
        pick = near[np.argmin(d[near])]
        if prev:
            team = team_of[prev[-1][0]]
            mates = [n for n in near if team_of[ids[n]] == team and ids[n] != prev[-1][0]]
            if mates:
                m = mates[int(np.argmin(d[mates]))]
                if d[m] <= d[pick] + KINK_BENEFIT_M:
                    pick = m
        extra.append((i, [ids[pick], max(0, i - 1), min(len(f) - 1, i + 1)]))
    return sorted(runs + [r for _, r in extra], key=lambda r: r[1])


def possession(df: pd.DataFrame, fps: float) -> pd.DataFrame:
    """Spells where one player has the ball under control."""
    p = df[df["kind"].isin(PEOPLE) & (df["team"] >= 0) & df["x_m"].notna()]
    ball = df[df["kind"] == "ball"].set_index("frame")[["x_m", "y_m"]]
    frames = ball.index
    X = p.pivot_table(index="frame", columns="track_id", values="x_m").reindex(frames)
    Y = p.pivot_table(index="frame", columns="track_id", values="y_m").reindex(frames)
    dist = np.hypot(
        X.to_numpy() - ball[["x_m"]].to_numpy(), Y.to_numpy() - ball[["y_m"]].to_numpy()
    )
    dist = np.where(np.isnan(dist), np.inf, dist)
    nearest = dist.argmin(axis=1)
    near_d = dist[np.arange(len(frames)), nearest]
    ids = X.columns.to_numpy()
    holder = np.full(len(frames), -1)
    cur = -1  # column of the current holder; he keeps the ball unless clearly beaten
    for i in range(len(frames)):
        j, d = nearest[i], near_d[i]
        if cur != -1 and dist[i, cur] <= CONTROL_RADIUS_M and (
            dist[i, cur] - d < KEEP_MARGIN_M
        ):
            j = cur
        cur = j if dist[i, j] <= CONTROL_RADIUS_M else -1
        holder[i] = ids[cur] if cur != -1 else -1

    # a touch changes the ball's velocity; a ball merely rolling past does not
    k = max(1, int(round(TOUCH_WINDOW_S * fps)))
    bx = ball.reindex(range(int(frames.min()) - k, int(frames.max()) + k + 1))
    bx = bx.rolling(3, center=True, min_periods=1).mean()
    before = (bx - bx.shift(k)) * fps / k
    after = (bx.shift(-k) - bx) * fps / k
    dv = np.hypot(after.x_m - before.x_m, after.y_m - before.y_m)
    dv_now = dv.reindex(frames).fillna(0.0).to_numpy()
    dv = dv.rolling(2 * k + 1, center=True, min_periods=1).max()
    dv = dv.reindex(frames).fillna(np.inf).to_numpy()  # unknown: allow

    team_of = p.groupby("track_id")["team"].first()
    px, py = X.to_numpy(), Y.to_numpy()
    col = {t: i for i, t in enumerate(X.columns)}
    runs, start = [], 0
    f = frames.to_numpy()
    for i in range(1, len(f) + 1):
        if i == len(f) or holder[i] != holder[start] or f[i] != f[i - 1] + 1:
            dur = (i - start) / fps
            touched = dur >= TOUCH_FREE_S or dv[start:i].max() >= TOUCH_DV
            if holder[start] != -1 and dur >= CONTROL_MIN_S and touched:
                runs.append([holder[start], start, i - 1])
            start = i
    runs = add_deflections(runs, f, dist, dv_now, ids, team_of, fps)
    dur = lambda r: (f[r[2]] - f[r[1]] + 1) / fps  # noqa: E731
    # a brief spell starting the instant another player's spell ends is that
    # player's kick going past a close opponent or team-mate, not a touch
    kept = []
    for r in runs:
        if kept and kept[-1][0] != r[0] and dur(r) <= NICK_MAX_S and (
            (f[r[1]] - f[kept[-1][2]]) / fps <= ADJACENT_S
        ):
            continue
        kept.append(r)
    runs = kept
    runs = [r for n, r in enumerate(runs) if not (
        0 < n < len(runs) - 1
        and team_of[runs[n - 1][0]] == team_of[runs[n + 1][0]] != team_of[r[0]]
        and dur(r) <= NICK_MAX_S
        and (f[runs[n + 1][1]] - f[runs[n - 1][2]]) / fps <= SAME_PLAYER_GAP_S
    )]
    merged = []
    for r in runs:  # same player again shortly after = one spell (dribble)
        if merged and merged[-1][0] == r[0] and (
            (f[r[1]] - f[merged[-1][2]]) / fps <= SAME_PLAYER_GAP_S
        ):
            merged[-1][2] = r[2]
        else:
            merged.append(r)
    rows = []
    for t, a, b in merged:
        c = col[t]
        rows.append(dict(
            track_id=int(t), team=int(team_of[t]),
            start_frame=int(f[a]), end_frame=int(f[b]),
            start_s=f[a] / fps, end_s=f[b] / fps, duration_s=(f[b] - f[a] + 1) / fps,
            start_x=px[a, c], start_y=py[a, c], end_x=px[b, c], end_y=py[b, c],
        ))
    return pd.DataFrame(rows)


def events(poss: pd.DataFrame, df: pd.DataFrame, fps: float) -> pd.DataFrame:
    """Consecutive spells by different players: a pass or a turnover.

    If play stopped in between (long gap, or ball out of sight) it is a restart.
    """
    seen = np.sort(df.loc[df["kind"] == "ball", "frame"].to_numpy())
    rows = []
    for a, b in zip(poss.itertuples(), poss.iloc[1:].itertuples()):
        length = float(np.hypot(b.start_x - a.end_x, b.start_y - a.end_y))
        same = a.team == b.team
        if a.track_id == b.track_id or (same and length < PASS_MIN_M):
            continue  # the same player again is a carry, not a pass
        gap = b.start_frame - a.end_frame - 1
        known = np.searchsorted(seen, b.start_frame) - np.searchsorted(
            seen, a.end_frame, side="right")
        stopped = gap / fps > RESTART_GAP_S or (gap - known) / fps > RESTART_LOST_S
        rows.append(dict(
            type="restart" if stopped else "pass" if same else "turnover",
            team=a.team, from_id=a.track_id, to_id=b.track_id,
            start_frame=a.end_frame, end_frame=b.start_frame,
            start_s=a.end_s, end_s=b.start_s,
            start_x=a.end_x, start_y=a.end_y, end_x=b.start_x, end_y=b.start_y,
            length_m=length,
            forward_m=b.start_x - a.end_x,  # sign depends on attacking direction
        ))
    return pd.DataFrame(rows)


def player_stats(df, poss, ev, fps) -> pd.DataFrame:
    p = df[df["kind"].isin(PEOPLE)].sort_values(["track_id", "frame"])
    g = p.groupby("track_id")
    dt = g["frame"].diff() / fps
    step = np.hypot(g["x_m"].diff(), g["y_m"].diff())
    step = step.where(dt <= 0.5)  # do not count jumps across tracking gaps
    speed = (step / dt).groupby(p["track_id"])
    out = pd.DataFrame({
        "team": g["team"].first(),
        "kind": g["kind"].agg(lambda s: s.mode().iloc[0]),
        "seen_s": g.size() / fps,
        "distance_m": step.groupby(p["track_id"]).sum(),
        "avg_speed_ms": speed.mean(),
        "top_speed_ms": speed.quantile(0.99),
        "avg_x": g["x_m"].mean(), "avg_y": g["y_m"].mean(),
    })
    if len(poss):
        out["possession_s"] = poss.groupby("track_id")["duration_s"].sum()
        out["touches"] = poss.groupby("track_id").size()
    if len(ev):
        passes = ev[ev["type"] == "pass"]
        out["passes"] = passes.groupby("from_id").size()
        out["received"] = passes.groupby("to_id").size()
        out["lost_ball"] = ev[ev["type"] == "turnover"].groupby("from_id").size()
        out["won_ball"] = ev[ev["type"] == "turnover"].groupby("to_id").size()
    return out.fillna(0).round(2).reset_index()


def report(raw, df, poss, ev, fps) -> str:
    def jitter(d):
        p = d[d["kind"].isin(PEOPLE)].sort_values(["track_id", "frame"])
        g = p.groupby("track_id")
        s = np.hypot(g["x_m"].diff(), g["y_m"].diff()) / (g["frame"].diff() / fps)
        return (s > 12).mean()

    def ball_fast(d):
        b = d[d["kind"] == "ball"].sort_values("frame")
        s = np.hypot(b.x_m.diff(), b.y_m.diff()) / (b.frame.diff() / fps)
        return int((s > BALL_MAX_SPEED).sum())

    n = int(df["frame"].max()) + 1
    count = lambda d: d[d["kind"] != "ball"]["track_id"].nunique()  # noqa: E731
    lines = [
        f"tracks (players, goalkeepers, referees): {count(raw)} -> {count(df)}",
        f"player steps faster than 12 m/s: {jitter(raw):.1%} -> {jitter(df):.1%}",
        f"ball steps faster than {BALL_MAX_SPEED:.0f} m/s: "
        f"{ball_fast(raw)} -> {ball_fast(df)}",
        f"ball position known: {(df['kind'] == 'ball').sum()}/{n} frames",
    ]
    if len(poss):
        share = poss.groupby("team")["duration_s"].sum()
        lines.append(
            f"ball under control: {share.sum():.1f} s of {n / fps:.1f} s; "
            + ", ".join(f"team {t}: {s / share.sum():.0%}" for t, s in share.items())
        )
    if len(ev):
        for t, g in ev.groupby("team"):
            lines.append(
                f"team {t}: {(g.type == 'pass').sum()} passes, "
                f"{(g.type == 'turnover').sum()} turnovers"
            )
    return "\n".join(lines)


def analyse(raw: pd.DataFrame, fps: float):
    df = clean(raw, fps)
    poss = possession(df, fps)
    ev = events(poss, df, fps) if len(poss) else pd.DataFrame()
    return df, poss, ev, player_stats(df, poss, ev, fps)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tracking", required=True)
    a = ap.parse_args(argv)
    raw = pd.read_csv(a.tracking)
    meta = os.path.join(os.path.dirname(a.tracking), "meta.json")
    if os.path.exists(meta):
        import json
        with open(meta) as f:
            m = json.load(f)
        if m.get("detector") == "generic":
            # a moving camera loses players at the picture's edge, so a piece that
            # starts seconds later nearby is often someone else: join only short breaks
            global RELINK_MAX_GAP_S, RELINK_MAX_M
            RELINK_MAX_GAP_S = 1.5
            RELINK_MAX_M = 15.0 * m["pitch"][0] / 120.0
    t = raw.drop_duplicates("frame").sort_values("frame")
    fps = float(1 / np.median(np.diff(t["time_s"]) / np.diff(t["frame"])))
    df, poss, ev, players = analyse(raw, fps)
    d = os.path.dirname(a.tracking)
    for name, table in [("tracking_clean", df), ("possession", poss),
                        ("events", ev), ("players", players)]:
        table.to_csv(os.path.join(d, name + ".csv"), index=False, float_format="%.3f")
    text = report(raw, df, poss, ev, fps)
    with open(os.path.join(d, "analysis.txt"), "w") as f:
        f.write(text + "\n")
    print(text)
    if len(ev):
        print(ev[["type", "team", "from_id", "to_id", "start_s", "end_s",
                  "length_m"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
