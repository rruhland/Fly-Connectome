"""CL2105. One paired native practice batch and a three-height stability screen."""
from pathlib import Path
import sys
import numpy as np

from . import rally_depth105_fit as fit
from .rally_depth105_fit import checked, save, PRACTICE, ROOT, live, history


def amount(prediction):
    return np.clip((prediction-35.)/18.,0.,1.)


def directions():
    rng = np.random.default_rng(210500)
    individual = np.vstack((np.eye(10), -.5*np.eye(10)))
    fields = np.clip(.63*rng.standard_normal((56,10)), -1.6, 1.6)
    fields[:,[0,4,5,9]] *= .2
    return np.vstack((np.zeros(10),individual, -individual, fields, -fields))


def trial(row, direction, limits):
    change = live.correction(direction, row["f"], amount(row["prediction"]), limits)
    tape = np.array(row["base"]["tape"])
    assert tape.shape == (46,5)
    k = row["k"]
    tape[k:k+len(change)] += change
    return np.clip(tape,-.8,.8)


def select(rows, fields):
    wins = np.array([r["wins"] for r in rows],dtype=int)
    nominal = wins[:,:,0].sum(0)
    stable = wins.min(2).sum(0)
    total = wins.sum((0,2))
    radius = np.array([r["radius"] for r in rows])
    return min(range(len(fields)),key=lambda i:(-nominal[i], -stable[i], -total[i],
               np.max(radius[:,i]) + 2*np.linalg.norm(fields[i]), np.mean(radius[:,i])))


def run():
    from . import rival_symmetry_match as match
    files = {Path(__file__)}
    risk = checked(fit.DETAILS, files)
    fields = directions()
    rows = []
    selected = {tuple(r["index"]):r for r in risk["rows"] if amount(r["prediction"])}
    with match.native(files) as court:
        for row in fit.cases(files):
            if tuple(row["index"]) not in selected:
                continue
            saved = selected.pop(tuple(row["index"]))
            assert np.array_equal(row["x"],saved["x"])
            row["prediction"] = saved["prediction"]
            tapes = {i:match.env.fixed(trial(row,v,court.limits)) for i,v in enumerate(fields)}
            table = court.run(row["state"],tapes,heights=(0.,-2.,2.))
            assert table[0]["grades"][0] == row["base"]["grades"][0]
            grades = [r["grades"][0] for r in table.values()]
            wins = np.array([[g["win"] for g in r["grades"]] for r in table.values()])
            radius = np.array([g["exit"][8]*1000 if g["hit"] else 100 for g in grades])
            rows.append(dict(index=row["index"], wins=wins, radius=radius,
                             grades=grades, prediction=row["prediction"]))
            print(row["index"],wins[:,0].sum(),wins.all(1).sum(),min(radius),
                  round(history.history.cpu(),1),flush=True)
        assert not selected
        best = select(rows, fields)
        print("chosen",best, fields[best])
        for r in rows:
            print(r["index"],r["wins"][best], np.round(r["radius"][[0,best]],2))
        save(PRACTICE, files, rows=rows, fields=fields, selected=best, checks=court.checks)


if __name__=="__main__":
    sys.setrecursionlimit(7800)
    run()
