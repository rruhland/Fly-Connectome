"""CL2039. Equal-budget acquisition of continuous joint feedback, no gradients."""
import argparse
from time import process_time

import numpy as np

from . import field_rates_train as search
from .response_rate39_practice import bank, initial, play, ROOT

ROLES = ("conditional", "unconditional")
STEPS = 144
WIDTH = 20
SHOTS = 32


def candidates(data):
    return [[np.flatnonzero((data.seed % 4 == i) & (data.dropped == state))
             for state in (True, False)] for i in range(4)]


def select(sets, rng):
    return np.concatenate([rng.choice(lanes, count) for pair in sets
                           for lanes, count in zip(pair, (2, 6), strict=True)])


def fitness(values):
    score = values[:, :, 0]-values[0:1, :, 0]
    for threshold, cost in ((1, 1.), (2, .75)):
        lost = (values[0:1, :, 1] >= threshold) & (values[:, :, 1] < threshold)
        score -= cost*lost
    return score.mean(axis=1)


def acquire(role):
    start = process_time()
    data = bank.Bank.read("practice")
    sets = candidates(data)
    original = initial()
    optimizer = search.Population(original, np.random.default_rng(3908531), sigma=.6, size=WIDTH)
    draws = np.random.default_rng(3908532)
    metrics, indices, means = [], [], []
    for epoch in range(STEPS):
        ix = select(sets, draws)
        indices.append(ix)
        weights = np.vstack([original, optimizer.mean, optimizer.proposals()])
        group = data.take(np.tile(ix, len(weights)))
        input_signal = group.timing if role == "conditional" else np.zeros(len(group.timing))
        scores = play(group, np.repeat(weights, SHOTS, axis=0), input_signal)
        values = scores.reshape(len(weights), SHOTS, -1)
        ranks = fitness(values)
        means.append(optimizer.mean.copy())
        metrics.append([ranks[1], optimizer.scale, *values[0].mean(0), *values[1].mean(0)])
        optimizer.update(ranks[2:])
        if not np.isfinite(optimizer.mean).all():
            raise ValueError("Unstable readout")
        if not (epoch+1) % 24:
            print(role, epoch+1, np.mean(metrics[-24:], axis=0)[[0, 1, 3, 9]].round(3),
                  round(process_time()-start, 3), flush=True)
    return dict(params=optimizer.mean, means=np.array(means), indices=np.stack(indices),
                metrics=np.array(metrics))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--role", choices=ROLES)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    for role in ROLES:
        if args.role and role != args.role:
            continue
        start = process_time()
        fit = acquire(role)
        path = ROOT / (role+".npz")
        if args.record and not path.exists():
            with path.open("xb") as stream:
                np.savez_compressed(stream, **fit)
        with np.load(path, allow_pickle=False) as value:
            for k, array in fit.items():
                np.testing.assert_array_equal(array, value[k])
        print("Verified", role, "CPU s", round(process_time()-start, 3), flush=True)


if __name__ == "__main__":
    main()
