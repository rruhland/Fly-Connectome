"""CL2064. Equal exposure to paired training drops for general and specialist motor practice."""
import argparse
from time import process_time

import numpy as np

from . import flex_rate64_practice as sim, field_rates_train as search
from .flex_rate64_practice import bank, motor, old, ROOT

SIZE, STEPS, SHOTS = 16, 112, 32
FIT = ROOT/"FIT.md"
ROLES = ("conditional", "general")


def paired(data):
    ix = np.flatnonzero(np.arange(len(data.seed)) % 16 < 8)
    keep = ix[~(data.dropped[ix] | data.dropped[ix+8])]
    assert np.array_equal(data.seed[keep], data.seed[keep+8])
    return [keep[data.seed[keep] % 4 == i] for i in range(4)]


def utility(v):
    score = v[:, :, 0]+1.10*v[:, :, 17]-.16*v[:, :, 16]-.035*v[:, :, 12]-.042*v[:, :, 8]
    diff = score-score[:1]
    for n, penalty in enumerate((.9, 1.15, .75, .50), start=1):
        diff -= penalty*((v[:1, :, 1] >= n) & (v[:, :, 1] < n))
    return diff


def fit(role):
    t = process_time()
    data = bank.read("practice")
    prior = old.screen.models()["unconditional"]
    draws = sim.sensor(data)
    sets = paired(data)
    n = 4 if role == "conditional" else 1
    pop = [search.Population(bank.ZERO.copy(), np.random.default_rng(640681+i), sigma=.95, size=SIZE)
           for i in range(n)]
    rng = np.random.default_rng(6406841)
    metrics, means, indices = [], [], []
    for epoch in range(STEPS):
        half = np.concatenate([rng.choice(pool, 4, replace=False) for pool in sets])
        ix = np.r_[half, half+8]
        assert len(ix) == SHOTS
        indices.append(ix)
        proposals = np.stack([np.vstack([bank.ZERO, opt.mean, opt.proposals()]) for opt in pop], axis=1)
        means.append(proposals[1].copy())
        prob = data.timing[ix] if n > 1 else np.ones((SHOTS, 1))
        assert not data.dropped[ix].any()
        mix = (prob @ proposals).reshape(-1, motor.DIM)
        selected = np.tile(ix, SIZE+2)
        value = sim.play(data.take(selected), prior, mix, draws.take(selected))
        v = value.reshape(SIZE+2, SHOTS, -1)
        gain = utility(v)
        metrics.append([gain[1].mean(), *v[:2].mean(axis=1).ravel(), *[p.scale for p in pop]])
        for i, opt in enumerate(pop):
            opt.update(gain[2:] @ (prob[:, i]+.03))
            if not np.isfinite(opt.mean).all():
                raise ValueError("unstable search")
        if (epoch+1) % 16 == 0:
            print(role, epoch+1, np.mean(metrics[-16:], axis=0)[[0, 2, 20, 9, 27]].round(3),
                  round(process_time()-t, 2), flush=True)
    return dict(params=np.stack([p.mean for p in pop]), means=np.array(means),
                indices=np.array(indices), metrics=np.array(metrics))


def models():
    with (np.load(ROOT/"conditional.npz", allow_pickle=False) as a,
          np.load(ROOT/"general.npz", allow_pickle=False) as b):
        np.testing.assert_array_equal(a["indices"], b["indices"])
        np.testing.assert_array_equal(a["metrics"][:, 1:19], b["metrics"][:, 1:19])
        return a["params"], b["params"][0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--role", choices=ROLES)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    assert FIT.exists() and bank.PLAN.exists()
    for role in ROLES:
        if args.role and role != args.role:
            continue
        t = process_time()
        result = fit(role)
        path = ROOT/(role+".npz")
        if args.record:
            with path.open("xb") as f:
                np.savez_compressed(f, **result)
        with np.load(path, allow_pickle=False) as saved:
            for k, a in result.items():
                np.testing.assert_array_equal(a, saved[k])
        print("Verified", role, "CPU", round(process_time()-t, 2), flush=True)


if __name__ == "__main__":
    main()
