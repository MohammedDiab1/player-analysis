"""Sweep event-detection thresholds on Metrica game 1, clean and with noise.

    player-analysis tune '{"CONTROL_RADIUS_M": [1.5, 2.0], "TOUCH_DV": [4, 6]}'

Prints pass and turnover F1 (clean / noisy) for every combination. Tune on
game 1 only, then report game 2 with `validate-events`.
"""

import argparse
import itertools
import json

import numpy as np
import pandas as pd

from .. import events
from . import metrica as v

MINUTES, NOISE_M = 45, 0.3


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("grid", help="JSON object: threshold name -> list of values")
    a = ap.parse_args(argv)
    grid = json.loads(a.grid)

    n = int(MINUTES * 60 * v.FPS)
    t = pd.read_csv(v.DATA.format(g=1, name="RawEventsData"))
    t = t[t["Start Frame"] <= n].reset_index(drop=True)
    p = t[t["Type"] == "PASS"]
    passes = pd.DataFrame({"from_id": v.pid(p["From"]), "to_id": v.pid(p["To"]),
                           "start_s": p["Start Time [s]"]}).reset_index(drop=True)
    turns = v.true_turnovers(t).reset_index(drop=True)
    data = {}
    for noise in (0.0, NOISE_M):
        raw = v.load_tracking(1, n)
        if noise:
            raw[["x_m", "y_m"]] += np.random.default_rng(0).normal(0, noise, (len(raw), 2))
        data[noise] = events.clean(raw, v.FPS)

    def f1(found, truth):
        hits, a_, b_ = v.score(found, truth)
        return 0.0 if hits == 0 else 2 * hits / (a_ + b_)

    for combo in itertools.product(*grid.values()):
        setting = dict(zip(grid, combo))
        for name, value in setting.items():
            setattr(events, name, value)
        out = []
        for df in data.values():
            ev = events.events(events.possession(df, v.FPS), df, v.FPS)
            out += [f1(ev[ev.type == "pass"], passes),
                    f1(ev[ev.type == "turnover"], turns)]
        print(f"pass F1 {out[0]:.3f}/{out[2]:.3f}  turnover F1 {out[1]:.3f}/{out[3]:.3f}  "
              f"{setting}", flush=True)


if __name__ == "__main__":
    main()
