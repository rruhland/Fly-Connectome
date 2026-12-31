"""CL2105. Learn signed vertical risk and practice a shared joint response offline."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import rally_depth105 as live
from . import rally_serve88_archive as history, rally_serve88_score as score
from .rally_depth105 import ROOT
from .rally_serve88_archive import checked, save

PANEL = dict(**history.PANELS, confirmed=("cl2077_rival_field", "carry"))
PLAN = ROOT/"PROTOCOL.md"
PRACTICE = ROOT/"practice.json.gz"
DETAILS = ROOT/"risk.json"


def cases(files):
    files.update([PLAN, *(Path(m.__file__) for m in
                  (sys.modules[__name__], live, live.arrival_clock, history, score, history.history))])
    rows = [r for p in (score.trial.RESULT, score.CONFIRM) for r in checked(p, files)["rows"]]
    with patch.object(history, "PANELS", PANEL):
        for case, row in zip(history.cases(tuple(PANEL),files), rows, strict=True):
            index,p,r,cue,start,end = case
            assert index == row["index"]
            base = score.resolved(row,"current")
            f = np.array(r["choice"]["f"])
            assert np.array_equal(f, row["f"])
            g = base["grades"][0]
            a = np.array(g["approach"])
            offset = a[1:4]-a[4:7]
            normal = a[7:10]
            signed = -1000 * (offset[2] - normal[2]*(offset@normal))
            k, x = None, None
            if row["old"] is None and abs(f[0]) <= .24:
                for k, obs in enumerate(p["obs"][cue:cue+40]):
                    x = live.features(f,k,obs[1])
                    if x is not None:
                        assert (k+1)/60 < a[0] and g["hit"]
                        break
            yield dict(index=index, f=f, state=end, base=base, signed=signed, k=k, x=x)


def fit(x, y):
    return np.linalg.solve(x.T@x + np.eye(x.shape[1]), x.T@y)


def risks(files):
    data = [c for c in cases(files) if c["x"] is not None]
    inputs = np.stack([r["x"] for r in data])
    labels = np.array([r["signed"] for r in data])
    panels = np.array([r["index"][0] for r in data])
    coef = fit(inputs, labels)
    cross = np.array([inputs[i] @ fit(inputs[panels!=p], labels[panels!=p])
                      for i,p in enumerate(panels)])
    errors = abs(cross-labels)
    for i,r in enumerate(data):
        r.update(prediction=r["x"]@coef, held=cross[i])
    return data, coef, errors


def warning():
    files = set()
    data, coef, errors = risks(files)
    print(len(errors), "MAE", np.mean(errors), "worst", max(errors))
    rows = []
    for r in data:
        actual = r["base"]["grades"][0]
        rows.append({**{k:r[k] for k in ("index", "k", "x", "f", "prediction", "signed", "held")},
                     "win":actual["win"]})
        if max(r["signed"],r["held"],r["prediction"]) > 29:
            print(r["index"], np.round([r["prediction"],r["signed"],r["held"]],1),
                  np.round(r["f"],3), round(actual["approach"][0]*60-r["k"],1), actual["win"])
    save(DETAILS, files, coef=coef, rows=rows, mae=errors.mean())
