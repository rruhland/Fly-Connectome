"""Check late returns and actual motion against every matched training condition."""
from functools import lru_cache
from pathlib import Path
from time import process_time
import json

import numpy as np

from . import pitch_share127_train as train
from .pitch_share127_train import fit, ROOT, run

SEED = 2127800
ROLES = ("carry", "reset", "frozen", "reverse", "share", "lift", "opposite", "common", "fixed", "prior")
TAPE = ROOT/"screen.npz"
SUMMARY = ROOT/"screen.json"


@lru_cache(maxsize=1)
def learned():
    w, common, fixed = [train.load(k)[0] for k in train.ROLES]
    lift = train.valid(w, "common")
    return dict(zip(ROLES, (w, w, w, w, w-lift, lift, 2*lift-w, common, fixed, w*0), strict=True))


def files():
    return train.files() | fit.src.pin([Path(__file__), *(ROOT/(a+".npz") for a in train.ROLES)])


def effects(a, b, k):
    delta = ((a >= k)*1-(b >= k)*1) if k else (a-b)
    total = delta.sum(axis=1)
    return dict(gain=int(np.maximum(delta, 0).sum()), loss=int(-np.minimum(delta, 0).sum()),
                net=int(total.sum()), omit=int(total.sum()-total.max()),
                better=int((total > 0).sum()), worse=int((total < 0).sum()))


def summary(y):
    def count(x):
        return dict(total=int(x.sum()), reached=[int(np.sum(x >= n)) for n in fit.LEVELS],
                    mean=x.mean(), median=np.median(x), best=int(x.max()))
    return dict(all=count(y[..., 1]), first=count(y[:, 0, 1]), second=count(y[:, 1, 1]),
                later=count(y[:, 1:, 1]), small=count(y[..., 2]), large=count(y[..., 3]),
                roughness=900.*np.sqrt(y[..., 15].sum()/y[..., 16].sum()),
                reversals=y[..., 19:22].sum(axis=(0, 1)).astype(int).tolist(),
                measured=np.sqrt(y[..., 16].sum()/(len(y)*y.shape[1]*50)),
                hold=y[..., 18].mean(), motion=y[..., 15:].mean(axis=(0, 1)).tolist())


def describe(series, roles):
    result = {}
    for k, y in zip(roles, series, strict=True):
        changes = [effects(series[0, ..., 1], y[..., 1], n) for n in (1, 2, 3, 4, 0)]
        result[k] = dict(**summary(y), differences=changes)
    return result


def pilot():
    with np.load(ROOT/"pilot.npz", allow_pickle=False) as old:
        assert json.loads(str(old["pins"])) == fit.pins()
        x = old["test"]
        names = ("carry", "lift", "share", "opposite", "prior", "reset", "frozen", "reverse")
        return dict(data=describe(x, names), cpu=float(old["cpu"]))


def study():
    start = process_time()
    arrays, setups = [], []
    w = learned()
    for i in range(24):
        d = train.batch(SEED+i, 16, 8, True)
        setups.append(d.config)
        group = [run(d, w["carry"], m)[0] for m in fit.fast.MODES]
        group.extend(run(d, [w[k] for k in ROLES[4:]]))
        arrays.append(group)
    panel = np.concatenate(arrays, axis=1)
    setups = np.concatenate(setups)
    assert panel.shape == (len(ROLES), 384, 8, fit.WIDTH)
    np.testing.assert_array_equal(panel[0, :, 0], panel[1, :, 0])
    np.testing.assert_array_equal(panel[..., 13], np.broadcast_to(panel[0, ..., 13], panel.shape[:-1]))
    with TAPE.open("xb") as f:
        np.savez_compressed(f, rows=panel, config=setups, roles=ROLES)
    masks = {"all": np.ones(len(setups), bool), "legacy": setups[:, 2] == -1,
             "gentle": setups[:, 10] < .22, "near": (setups[:, 10] >= .22) & (setups[:, 10] <= .57),
             "strong": setups[:, 10] > .57, "late": setups[:, 1] > .016}
    results = {k: describe(panel[:, pick], ROLES) for k, pick in masks.items()}
    for k, v in results["all"].items():
        print(k, v["all"]["reached"], v["all"]["best"], round(v["roughness"]),
              v["reversals"], round(v["hold"], 1), flush=True)
    a, b = (results["all"][k]["all"]["reached"] for k in ("carry", "prior"))
    more = bool(a[0] >= b[0] or a[1] > b[1] or a[2] > b[2])
    fit.src.write(SUMMARY, dict(results=results, extend=more, pilot=pilot(),
        training={k: train.load(k)[1] for k in train.ROLES},
        files=files() | fit.src.pin([TAPE]), cpu=process_time()-start))


if __name__ == "__main__":
    study()
