"""CL2044. Separate law changes, camera remounts, forecasts and actual actions."""
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch

import numpy as np
from . import response_rate39_live as trial, surface_return44 as learner
from .response_rate39_live import delivery, dev, live, screen
from . import desk_transfer37 as reviewed

ROOT = Path("artifacts/cl2044_surface_return")
PLAN = ROOT / "PROTOCOL.md"
MOTOR = trial.ROOT / "unconditional.npz"
N, T, SEED = 24, 12, 2044400


def sources():
    return reviewed.sources() | {Path(__file__), PLAN, MOTOR, *[Path(m.__file__) for m in
        (trial, trial.motor, trial.original, trial.original.timing, screen, screen.bank, learner,
         learner.old, learner.prior, dev, live.guard)], Path(live.s.__file__)}


def names(i):
    a = i % 4
    b = (a+1+(i//4)%3)%4
    return delivery.GROUPS[a], delivery.GROUPS[b]


def scenario(i, body):
    if i not in range(N) or body not in ("test", "desk"):
        raise ValueError("bad scenario")
    a, b = names(i)
    rng = np.random.default_rng(i+SEED)
    start = delivery.worlds.earlier.make(rng, a, T)
    other = delivery.worlds.earlier.make(rng, b, T)
    if body == "test":
        start[:, 106] = 0.
    # The arm, release and spin sequence stay on the first setup.
    start[4:8, [109, 142, 143]] = other[4:8, [109, 142, 143]]
    return start, trial.profile(SEED+i, body)


def actors():
    return {k: learner.Player(live.prior.player("curve"), k) for k in learner.MODES}


def run(body, i, params):
    start = process_time()
    p, law = scenario(i, body)
    players = actors()
    histories = {k: [] for k in players}
    data = []
    with patch.object(dev, "STUDY", SEED):
        for j in range(T):
            cached = {}
            for key, player in players.items():
                state, motor = player.estimate().values(), player.weights()
                token = state.tobytes(), motor.tobytes()
                if token not in cached:
                    y = trial.episode(p[j], law, i, j, motor, state, params, 0., "unconditional")
                    cached[token] = len(data)
                    data.append(y)
                row = cached[token]
                snapshot = player.summary()
                player.observe(data[row]["reading"])
                histories[key].append(dict(row=row, before=snapshot, after=player.summary()))
            starts = [data[k]["start"] for k in cached.values()]
            assert len(set(starts)) == 1
            if j == 0:
                assert len(cached) == 1
    cost = process_time()-start
    summary = {k:sum(data[t["row"]]["combined"] >= 2 for t in h) for k,h in histories.items()}
    print(body, i, names(i), len(data), summary, round(cost, 2), flush=True)
    return dict(body=body, i=i, names=names(i), data=data, histories=histories,
                cpu=cost, pins=delivery.pins(sources()))


def execute(body, indices):
    dev.locked()
    params = np.load(MOTOR, allow_pickle=False)["params"]
    for i in indices:
        dest = ROOT / f"{body}-{i}.json.gz"
        if dest.exists():
            d = delivery.read(dest)
            assert d["i"] == i and d["body"] == body
            continue
        delivery.store(dest, run(body, i, params))


if __name__ == "__main__":
    execute(sys.argv[1], [int(i) for i in sys.argv[2:]] or range(N))
