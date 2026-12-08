"""Does the options model agree with what professionals actually do?

For every labelled completed pass in a Metrica game we rate all team-mates at
the moment of the pass and see where the real receiver ranks.

    player-analysis validate-options --game 2
"""

import argparse

import numpy as np
import pandas as pd

from .. import options
from . import metrica as v

PITCH = (v.LENGTH, v.WIDTH)

def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", type=int, default=2)
    ap.add_argument("--minutes", type=float, default=45)
    a = ap.parse_args(argv)
    n = int(a.minutes * 60 * v.FPS)
    df = v.load_tracking(a.game, n)
    direction = options.attack_directions(df[df["frame"] < 50])  # kick-off shape
    t = pd.read_csv(v.DATA.format(g=a.game, name="RawEventsData"))
    t = t[t["Start Frame"] <= n]
    by_frame = dict(tuple(df.groupby("frame")))

    def rate(frame, player, team):
        near = pd.concat([by_frame[f] for f in (frame - 5, frame) if f in by_frame])
        return options.pass_options(options.snapshot(near, frame, v.FPS), player,
                                    direction[team], PITCH)

    rows = []
    for e in t[t["Type"] == "PASS"].itertuples():
        frm, to = int(e.From[6:]), int(e.To[6:])
        o = rate(e._5 - 1, frm, 0 if e.Team == "Home" else 1)
        if o.empty or to not in set(o["to_id"]):
            continue
        by_safe = o.sort_values("safe", ascending=False).reset_index(drop=True)
        rows.append(dict(
            n=len(o), safe=o.loc[o.to_id == to, "safe"].iloc[0],
            others=o.loc[o.to_id != to, "safe"].mean(),
            rank_safe=by_safe.index[by_safe.to_id == to][0] + 1,
            rank_score=o.index[o.to_id == to][0] + 1,
            offside=o.loc[o.to_id == to, "offside"].iloc[0],
        ))
    r = pd.DataFrame(rows)
    print(f"game {a.game}: {len(r)} completed passes, "
          f"{r.n.mean():.1f} team-mates to choose from on average")
    print(f"'safe' for the real receiver: {r.safe.mean():.0%} "
          f"(other team-mates: {r.others.mean():.0%})")
    for name, col in [("safest", "rank_safe"), ("best score", "rank_score")]:
        print(f"real receiver ranked by {name}: top-1 {np.mean(r[col] == 1):.0%}, "
              f"top-3 {np.mean(r[col] <= 3):.0%}, median rank {r[col].median():.0f} "
              f"(chance top-1 {np.mean(1 / r.n):.0%}, top-3 {np.mean(3 / r.n):.0%})")
    print(f"real receiver flagged offside: {r.offside.mean():.1%}")

    lost = t[(t["Type"] == "BALL LOST") & t["Subtype"].fillna("").str.contains("INTERCEPTION")]
    best = [rate(e._5 - 1, int(e.From[6:]), 0 if e.Team == "Home" else 1)
            for e in lost.itertuples()]
    best = [o["safe"].max() for o in best if len(o)]
    print(f"intercepted passes: {len(best)}; safest option available at that "
          f"moment averaged {np.mean(best):.0%}")


if __name__ == "__main__":
    main()
