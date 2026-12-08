"""Score the possession/pass logic against Metrica's hand-labelled events.

    player-analysis validate-events --game 1 [--noise 0.3]

--noise adds random position error (metres) to mimic video tracking.
"""

import argparse

import numpy as np
import pandas as pd

from .. import events as analyse
from ..paths import METRICA

DATA = str(METRICA / "Sample_Game_{g}" / "Sample_Game_{g}_{name}.csv")
LENGTH, WIDTH, FPS = 105.0, 68.0, 25.0
MATCH_S = 2.0


def load_tracking(game: int, max_frames: int | None) -> pd.DataFrame:
    parts = []
    for team_id, team in enumerate(["Home", "Away"]):
        path = DATA.format(g=game, name=f"RawTrackingData_{team}_Team")
        names = pd.read_csv(path, skiprows=2, nrows=0).columns
        raw = pd.read_csv(path, skiprows=3, header=None, nrows=max_frames)
        frame = raw[1].to_numpy() - 1
        for c in range(3, len(names) - 1, 2):
            label = names[c]
            is_ball = label == "Ball"
            if is_ball and team_id == 1:
                continue
            parts.append(pd.DataFrame({
                "frame": frame,
                "kind": "ball" if is_ball else "player",
                "track_id": -1 if is_ball else int(label.replace("Player", "")),
                "team": -1 if is_ball else team_id,
                "x_m": raw[c].to_numpy() * LENGTH,
                "y_m": raw[c + 1].to_numpy() * WIDTH,
            }))
    df = pd.concat(parts, ignore_index=True).dropna(subset=["x_m"])
    df["time_s"] = df["frame"] / FPS
    df["interpolated"] = False
    return df


def score(ev: pd.DataFrame, truth: pd.DataFrame, keys=("from_id", "to_id"),
          when="start_s") -> tuple[int, int, int]:
    """Greedy one-to-one match on the key columns within MATCH_S of the time."""
    used, hits = set(), 0
    for e in ev.itertuples():
        same = np.ones(len(truth), dtype=bool)
        for k in keys:
            same &= (truth[k] == getattr(e, k)).to_numpy()
        dt = (truth[when] - getattr(e, when)).abs()
        cand = dt[same & (dt <= MATCH_S).to_numpy() & ~truth.index.isin(used)]
        if len(cand):
            used.add(cand.idxmin())
            hits += 1
    return hits, len(ev), len(truth)


def pid(s: pd.Series) -> pd.Series:
    return s.str.replace("Player", "").astype(int)


def true_turnovers(t: pd.DataFrame) -> pd.DataFrame:
    """A labelled BALL LOST followed by an opponent's RECOVERY."""
    lost = t[t["Type"] == "BALL LOST"]
    rows = []
    for r in t[t["Type"] == "RECOVERY"].itertuples():
        f = r._5  # Start Frame
        c = lost[(lost["Team"] != r.Team) & (lost["Start Frame"] <= f)
                 & (lost["End Frame"] >= f - 3 * FPS)]
        if len(c):
            a = c.iloc[-1]
            rows.append(dict(from_id=int(a["From"].replace("Player", "")),
                             to_id=int(r.From.replace("Player", "")),
                             start_s=a["Start Time [s]"], end_s=f / FPS))
    return pd.DataFrame(rows).drop_duplicates(["from_id", "start_s"])


def fragment(raw: pd.DataFrame, every_s: float, rng) -> pd.DataFrame:
    """Break each player's track at random moments, as a video tracker would:
    drop 0.2-2 s of data and give the rest a new id (true id * 1000 + piece)."""
    out = []
    for tid, g in raw[raw["kind"] != "ball"].groupby("track_id"):
        f = g["frame"].to_numpy()
        piece = np.zeros(len(g), dtype=int)
        keep = np.ones(len(g), dtype=bool)
        t = f.min() + rng.exponential(every_s) * FPS
        while t < f.max():
            hole = rng.uniform(0.2, 2.0) * FPS
            keep &= ~((f >= t) & (f < t + hole))
            piece[f >= t + hole] += 1
            t += hole + rng.exponential(every_s) * FPS
        out.append(g.assign(track_id=tid * 1000 + piece)[keep])
    return pd.concat(out + [raw[raw["kind"] == "ball"]], ignore_index=True)


def score_relink(raw: pd.DataFrame) -> str:
    people = raw[raw["kind"] != "ball"]
    before = people["track_id"].nunique()
    linked = analyse.relink_tracks(people, FPS)
    pieces = people.groupby("track_id")["frame"].min().rename("f").reset_index()
    pieces["true"] = pieces["track_id"] // 1000
    breaks = before - pieces["true"].nunique()
    # which original piece ended up under which id
    new_of = dict(zip(people["track_id"], people["track_id"]))
    m = people.drop_duplicates("track_id").merge(
        linked[["frame", "x_m", "y_m", "track_id"]].rename(
            columns={"track_id": "new"}), on=["frame", "x_m", "y_m"])
    new_of = dict(zip(m["track_id"], m["new"]))
    joined = [(o, n) for o, n in new_of.items() if o != n]
    right = sum(o // 1000 == n // 1000 for o, n in joined)
    after = linked["track_id"].nunique()
    return (f"track pieces {before} (true players {pieces['true'].nunique()}, "
            f"breaks {breaks}) -> {after} after re-linking; joins made "
            f"{len(joined)}, to the right player {right} "
            f"({right / max(len(joined), 1):.0%}), breaks repaired "
            f"{right / max(breaks, 1):.0%}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", type=int, default=1)
    ap.add_argument("--minutes", type=float, default=45)
    ap.add_argument("--noise", type=float, default=0.0)
    ap.add_argument("--fragment", type=float, default=0.0,
                    help="break tracks about every N seconds and score re-linking")
    a = ap.parse_args(argv)
    n = int(a.minutes * 60 * FPS)
    raw = load_tracking(a.game, n)
    rng = np.random.default_rng(0)
    if a.noise:
        raw[["x_m", "y_m"]] += rng.normal(0, a.noise, (len(raw), 2))
    print(f"game {a.game}, first {a.minutes:.0f} min, noise {a.noise} m")
    if a.fragment:
        print(score_relink(fragment(raw, a.fragment, rng)))
        return
    df, poss, ev, _ = analyse.analyse(raw, FPS)

    t = pd.read_csv(DATA.format(g=a.game, name="RawEventsData"))
    t = t[t["Start Frame"] <= n].reset_index(drop=True)
    p = t[t["Type"] == "PASS"]
    passes = pd.DataFrame({"from_id": pid(p["From"]), "to_id": pid(p["To"]),
                           "start_s": p["Start Time [s]"]}).reset_index(drop=True)
    turns = true_turnovers(t).reset_index(drop=True)

    def line(name, found, truth, **kw):
        hits, n_found, real = score(found, truth, **kw)
        print(f"{name}: labelled {real}, detected {n_found}, correct {hits} -> "
              f"precision {hits / max(n_found, 1):.0%}, recall {hits / real:.0%}")

    line("passes", ev[ev["type"] == "pass"], passes)
    mine = ev[ev["type"] == "turnover"]
    line("turnovers (both players right)", mine, turns)
    line("turnovers (winner right)", mine, turns, keys=("to_id",), when="end_s")
    line("turnovers (time only)", mine, turns, keys=(), when="end_s")
    lost, rec = t[t["Type"] == "BALL LOST"], t[t["Type"] == "RECOVERY"]
    line("ball lost, by the right player", mine, pd.DataFrame(
        {"from_id": pid(lost["From"]), "start_s": lost["Start Time [s]"]}
    ).reset_index(drop=True), keys=("from_id",))
    line("ball won, by the right player", mine, pd.DataFrame(
        {"to_id": pid(rec["From"]), "end_s": rec["Start Time [s]"]}
    ).reset_index(drop=True), keys=("to_id",), when="end_s")


if __name__ == "__main__":
    main()
