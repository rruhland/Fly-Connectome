"""CL2004. Supplement sparse fast arrivals by varying flight time in optical practice."""
from pathlib import Path
import json

import numpy as np

from . import rival_center_fit as fit

PLAN = fit.ROOT/"SUPPORT.md"
LOCK = "e2356c7e3ba5c1f13904d12c74b14b5d718e3310fb3d46c2b512e94c7a73c055"
BANK = fit.ROOT/"fast.npz"
META = fit.ROOT/"support.json"


def prior(files):
    pins = json.loads(fit.META.read_bytes())["pins"]
    if fit.pins(pins) != pins or fit.pins([PLAN])[str(PLAN)] != LOCK:
        raise ValueError("Practice or protocol changed")
    files.update({fit.META, PLAN, *map(Path, pins)})


def samples(keys):
    rng = np.random.default_rng(2005)
    x = keys.copy()
    x[:, 2] = rng.uniform(.31, .56, size=len(x))
    x[:, 4] = -1.42/x[:, 2]+rng.normal(0., .23, size=len(x))
    x[:, 5] += rng.normal(-.15, .42, size=len(x))
    return np.vstack((x, x*[-1., 1., 1., -1., 1., 1.]))


def run():
    from scripts.experimental import tt1065_rotary_transfer as body
    assert not BANK.exists() and not META.exists()
    files = {Path(__file__), BANK}
    prior(files)
    with np.load(fit.SHIFT) as data, np.load(fit.BANK) as old:
        shift = data["shift"]
        keys = samples(old["keys"])
    arm = body.Arm()
    limits = np.asarray(fit.read(fit.CUTS)["limits"])
    codes = np.vstack([fit.fit(arm, shift, limits, block) for block in np.array_split(keys, 24)])
    assert np.isfinite(codes).all()
    with BANK.open("xb") as stream:
        np.savez_compressed(stream, keys=keys, codes=codes[:, :11])
    summary = dict(n=len(keys), cpu=fit.cpu(), pins=fit.pins(files),
                   percentiles=np.percentile(codes, [10, 50, 90], axis=0).tolist())
    META.write_text(json.dumps(summary, indent=2)+"\n")
    print(len(keys), np.round(summary["percentiles"], 4), fit.cpu())


def load(files):
    pins = json.loads(META.read_bytes())["pins"]
    if fit.pins(pins) != pins:
        raise ValueError("Practice changed")
    files.update({META, *map(Path, pins)})
    with np.load(fit.BANK) as first, np.load(BANK) as second:
        return tuple(np.vstack((first[k], second[k])) for k in ("keys", "codes"))


if __name__ == "__main__":
    run()
