"""CL2050. Acquire a learned second rate and a smaller primary adjustment."""
import argparse
from time import process_time
import numpy as np
from . import response_rate39_fit as earlier
from .response_expiry50_practice import play, prior, bank, motor, ROOT, evidence
from .response_smooth43_fit import fitness

STEPS = 168
SIZE = 20
SHOTS = 32


def learn():
    start = process_time()
    data = {name: bank.read("practice", name) for name in bank.BODIES}
    draws = {name: evidence.draws(value) for name, value in data.items()}
    with np.load(bank.ROOT/"fit.npz", allow_pickle=False) as baseline:
        schedule = baseline["draws"]
    chosen = earlier.candidates(data["train"])
    params = prior.models()["unconditional"]
    optimizer = earlier.search.Population(np.zeros(motor.DIM), np.random.default_rng(4304311),
                                          sigma=.8, size=SIZE)
    rng = np.random.default_rng(4304312)
    means, indices, summary = [], [], []
    for epoch in range(STEPS):
        body = bank.BODIES[epoch % 2]
        ix = earlier.select(chosen, rng)
        np.testing.assert_array_equal(ix, schedule[epoch])
        assert data[body].dropped[ix].sum() == 8
        batch = data[body].take(ix)
        proposals = np.vstack([optimizer.mean, optimizer.proposals()])
        ids = np.tile(ix, len(proposals))
        group = data[body].take(ids)
        scores = play(group, body, params, np.repeat(proposals, SHOTS, axis=0),
                      draws=draws[body].take(ids))
        base = play(batch, body, params, optimizer.mean, "unconditional", draws=draws[body].take(ix))
        values = np.vstack([base, scores]).reshape(SIZE+2, SHOTS, -1)
        assert np.all(values[:, :, 17] == values[:1, :, 17])
        values = values[:, :, :17]
        gain = fitness(values)
        indices.append(ix)
        means.append(optimizer.mean.copy())
        summary.append([gain[1], optimizer.scale, *values[:2].mean(1).ravel()])
        optimizer.update(gain[2:])
        if not np.isfinite(optimizer.mean).all():
            raise ValueError("Unstable update")
        if (epoch+1) % 24 == 0:
            print(epoch+1, np.mean(summary[-24:], axis=0)[[0, 1, 3, 20, 10, 27, 18, 35]].round(3),
                  round(process_time()-start, 3), flush=True)
    return dict(params=optimizer.mean, means=np.stack(means), draws=np.stack(indices),
                stats=np.array(summary))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    start = process_time()
    fit = learn()
    path = ROOT/"fit.npz"
    if args.record and not path.exists():
        with path.open("xb") as stream:
            np.savez_compressed(stream, **fit)
    with np.load(path, allow_pickle=False) as saved:
        for k, v in fit.items():
            np.testing.assert_array_equal(saved[k], v)
    print("Verified fit CPU s", round(process_time()-start, 3))


if __name__ == "__main__":
    main()
