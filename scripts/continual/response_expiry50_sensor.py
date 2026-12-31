"""CL2050. Infer refresh, repeat and exposure age from earlier public cue transitions."""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import argparse
import json
import numpy as np

ROOT = Path("artifacts/cl2050_response_expiry")
STEP = 1./30.
SIZE = 64


def approach(gap, speed):
    return (gap >= .040).astype(int)*3+(speed >= -.60).astype(int)+(speed > .20).astype(int)


def buckets(age, gap, speed):
    return approach(gap, speed), np.rint(np.clip(age*500., 0., 84.)).astype(int)


def transitions(samples):
    a, b = samples[:, :, :, :-1], samples[:, :, :, 1:]
    enabled = a[..., 0].astype(bool)
    return a[enabled], b[enabled]


@lru_cache(maxsize=1)
def tables():
    source = np.load(ROOT/"cues.npy", allow_pickle=False)[:, :16]
    a, b = transitions(source)
    kind = approach(a[:, 5], a[:, 6])
    result = np.empty((6, 85, SIZE, 3))
    for k in range(6):
        penalty = 25.*((kind//3 != k//3).astype(int)+(kind % 3 != k % 3).astype(int))
        for i in range(85):
            d = (a[:, 3]*1.e3-2*i)**2+penalty
            ix = np.argsort(d, kind="stable")[:SIZE]
            result[k, i] = b[ix][:, [1, 3, 4]]
    active = source[..., 0] > 0.
    starts = active & ~np.roll(active, 1, axis=3)
    assert not active[:, :, :, 0].any()
    initial = source[..., 3][starts]
    return result, initial


def predict():
    validation = np.load(ROOT/"cues.npy", allow_pickle=False)[:, 16:]
    a, b = transitions(validation)
    table, initial = tables()
    groups, index = buckets(a[:, 3], a[:, 5], a[:, 6])
    observed = table[groups, index]
    refresh = observed[:, :, 0]
    prob = refresh.mean(1)
    times = a[:, 3, None]+STEP-observed[:, :, 1]
    times = np.where((times >= .010) & (times <= .100), times, observed[:, :, 2])
    dt = np.divide((times*refresh).sum(1), refresh.sum(1), where=refresh.sum(1) > 0.,
                   out=np.full(len(a), STEP))
    fresh = b[:, 1].astype(bool)
    def subset(ix):
        if not ix.any():
            return dict(n=0)
        return dict(n=int(ix.sum()), observed=float(b[ix, 1].mean()), estimated=float(prob[ix].mean()),
                    brier=[float(np.mean((v-b[ix, 1])**2)) for v in (.88, prob[ix])])
    return dict(setups=len(initial), overall=subset(np.ones(len(a), bool)),
                after_fresh=subset(a[:, 1] > 0.), after_repeat=subset(a[:, 1] == 0.),
                by_approach=[subset(groups == k) for k in range(6)],
                by_age=[subset((a[:, 3] >= lo) & (a[:, 3] < hi))
                        for lo, hi in zip([0., .01, .02, .03, .04, .06, .1],
                                          [.01, .02, .03, .04, .06, .1, .17])],
                fresh=int(fresh.sum()), mae_ms=[float(np.mean(np.abs(t-b[fresh, 4]))*1.e3)
                                              for t in (STEP, dt[fresh])])


@dataclass
class Draws:
    """All sensor randomness is fixed per offer and common across proposals."""
    choice: np.ndarray
    start: np.ndarray
    exposure: np.ndarray
    residual: np.ndarray

    def take(self, ix):
        return Draws(**{k: v[ix] for k, v in vars(self).items()})


def draws(data):
    rng = np.random.default_rng([5005421, int(data.seed[0])])
    n, steps = data.noise.shape
    initial = tables()[1]
    return Draws(rng.integers(0, SIZE, (n, steps)), rng.choice(initial, n), rng.uniform(.04, .06, n),
                 np.where(np.isnan(data.noise), rng.normal(0., 1.15, (n, steps)), data.noise))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    result = predict()
    print(result)
    path = ROOT/"prediction.json"
    payload = json.dumps(result, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()
    if args.record and not path.exists():
        with path.open("xb") as f:
            f.write(payload)
    assert path.read_bytes() == payload


if __name__ == "__main__":
    main()
