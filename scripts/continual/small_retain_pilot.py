"""CL2005. Matched first, learned and frozen histories in independent Ready resets."""
from pathlib import Path
from time import process_time

import numpy as np

from . import small_excursion_panel as earlier
from . import small_retain_trial as trial

ROOT = Path("artifacts/cl2005_small_retain")
GROUPS = ("weak", "slow_weak", "lively", "nonlinear", "dissipative", "quick")
MODES = ("material_blend", "material_center", "both_blend", "both_center", "frozen", "prior")


def settings(seed=200505, count=24, offers=4, groups=GROUPS):
    rng = np.random.default_rng(seed)
    labels = [groups[i%len(groups)] for i in range(count)]
    p = np.stack([earlier.earlier.earlier.make(rng, label, offers) for label in labels])
    return dict(seed=seed, params=p, groups=labels, shifted=[i//len(groups)%3==1 for i in range(count)],
                camera=[seed*1000+i*10 for i in range(count)], error=trial.fit.learn.noise(rng, count))


def summarize(rows, groups):
    for k, games in rows.items():
        scores = np.asarray([[r["power"] for r in g] for g in games])
        mask = np.isin(groups, earlier.FITTED)
        after = scores[mask, 1:]
        weak = np.isin(groups, ("weak", "slow_weak"))
        print(k, "fitted", scores[mask].sum(axis=0), "after", after.sum(),
              [(after>=i).sum().item() for i in (1, 2, 3, 4)], "weak", scores[weak, 1:].sum(),
              "other", scores[~mask].sum(axis=0), flush=True)


def play(roster, modes, primary="blend", *, lag=False):
    import cv2
    cv2.setNumThreads(1)
    t0 = process_time()
    params = np.asarray(roster["params"])
    moved, q, u = trial.original.calibrations(params[:, 0], np.asarray(roster["error"]))
    policy = trial.fit.policy()
    body = [trial.public.Calibration.observe(policy, q[i:i+1], u[i:i+1]) for i in range(len(params))]
    games = {k:[] for k in modes}
    calls = 0
    for i, p in enumerate(params):
        rows, n = trial.history(p, roster["camera"][i], roster["shifted"][i], modes, primary,
                                moved.fork([i]), body[i], body[(i-3)%len(params)], lag)
        for k in modes:
            games[k].append(rows[k])
        calls += n
        if (i+1)%6==0 or i==len(params)-1:
            print(i+1, calls, round(process_time()-t0, 2), flush=True)
    summarize(games, roster["groups"])
    return dict(games=games, calls=calls, method=primary, lag=lag, encoder=q,
                calibration=[v.timing for v in body], cpu=process_time()-t0)


def pilot():
    roster = settings()
    result = play(roster, MODES)
    earlier.save(ROOT/"pilot.json.gz", dict(result, roster=roster))


if __name__=="__main__":
    pilot()
