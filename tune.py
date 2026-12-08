"""Sweep possession thresholds on Metrica game 1 (clean and noisy)."""
import itertools, sys
import numpy as np, pandas as pd
import analyse, validate_metrica as v

n = int(45 * 60 * 25)
t = pd.read_csv(v.DATA.format(g=1, name="RawEventsData")); t = t[t["Start Frame"] <= n].reset_index(drop=True)
p = t[t.Type == "PASS"]
passes = pd.DataFrame({"from_id": v.pid(p.From), "to_id": v.pid(p.To), "start_s": p["Start Time [s]"]}).reset_index(drop=True)
turns = v.true_turnovers(t).reset_index(drop=True)
data = {}
for noise in (0.0, 0.3):
    raw = v.load_tracking(1, n)
    if noise: raw[["x_m", "y_m"]] += np.random.default_rng(0).normal(0, noise, (len(raw), 2))
    data[noise] = analyse.clean(raw, 25.)

def f1(found, truth):
    h, a, b = v.score(found, truth)
    return 0 if h == 0 else 2 * h / (a + b)

def run(**kw):
    for k, x in kw.items(): setattr(analyse, k, x)
    out = []
    for noise, df in data.items():
        ev = analyse.events(analyse.possession(df, 25.), df, 25.)
        out += [f1(ev[ev.type == "pass"], passes), f1(ev[ev.type == "turnover"], turns), (ev.type == "turnover").sum()]
    print(f"pass {out[0]:.3f}/{out[3]:.3f} turn {out[1]:.3f}/{out[4]:.3f} n {out[2]}/{out[5]} (label {len(turns)}) score {out[1]+out[4]+0.5*(out[0]+out[3]):.3f}", kw, flush=True)

if __name__ == "__main__":
    grid = eval(sys.argv[1])
    for combo in itertools.product(*grid.values()):
        run(**dict(zip(grid, combo)))
