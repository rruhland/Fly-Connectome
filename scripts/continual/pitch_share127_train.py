"""Matched practice with a joint readout, common lift only or no association."""
import json
from pathlib import Path
import sys
from time import process_time

import numpy as np

from . import pitch_share127_fit as fit
from .pitch_share127_fit import ROOT, W, bank, run, scores

SEED = 2127400
EPOCHS = 320
ROLES = ("full", "common", "fixed")
PLAN = ROOT/"PRACTICE.md"


def files():
    return fit.pins() | fit.src.pin([Path(__file__), PLAN, ROOT/"pilot.npz"])


def batch(seed, rooms=10, offers=4, test=False):
    rng = np.random.default_rng([seed, 27])
    d = fit.draw(seed, rooms, offers, test)
    r = rng.uniform
    for i, row in enumerate(d.config):
        row[1] = r(.004, .021 if test else .016)
        row[2] = rng.choice((-1, -1, -1, 0, 2))
        if i % 2:
            row[3+7] = r(.24, .57)
    params = d.p.reshape(-1, 192)
    n = len(params)
    designs = np.zeros((rooms, 9))
    designs[:, 0] = r(29., 60., rooms)
    designs[:, 1] = 1.
    designs[:, 2] = r(-4., 1., rooms)
    designs[:, 3] = r(-16., 17., rooms)
    designs[:, 4] = rng.integers(4, size=rooms)
    designs[:, 5] = r(.13, .27, rooms)
    designs[:, 6] = r(.59, .69, rooms)
    designs[::3, 6] = r(.65, .79, len(designs[::3]))
    varying = rng.random(rooms) < .52
    designs[varying, 7:9] = r([.16, .002], [.42, .042], (int(varying.sum()), 2))
    reps = np.repeat(designs, offers, axis=0)
    reps[:, 3] += r(-2., 2., n)
    pos = r(-1., 1., (rooms, offers, 3))*[.010, .014, .02]
    pos[:, :, 2] += r(.210, .276, (rooms, 1))
    velocity = r(-1., 1., (n, 3))*[.03, .059, 0.]
    params[:] = bank.prior.sample.fitted.parameters(reps, pos.reshape(-1, 3), velocity)
    # Vary side threshold around the start depth without exposing position to the drive.
    d.lens[..., 5] = d.p[..., 117, None]-r(.029, .083, (rooms, offers, 1))
    return d


def objective(y):
    n = y[..., 1]
    hit = (1.1*(n >= 1)+3.1*(n >= 2)+5.6*(n >= 3)+3.*np.maximum(0., n-3.)+
           .18*y[..., 2]+.26*y[..., 3]+.77*y[..., 4])
    lost = (n == 0) & (n[-1] > 0)
    relief = np.sqrt(y[..., 15]/(y[..., 16]+45.))
    return (hit-1.45*lost-1.80*relief-.00018*y[..., 15]-.35*y[..., 19]
            -.025*y[..., 17]-.011*y[..., 18]-.78*y[..., 5])


def valid(w, role):
    x = w.copy()
    if role == "fixed":
        x[..., 19:24] = x[..., 43:48] = 0.
    if role == "common":
        x[..., 24:] = 0.
    return x


def train(role):
    if role not in ROLES:
        raise ValueError("unknown condition")
    t = process_time()
    path = ROOT/(role+".npz")
    if path.exists():
        raise FileExistsError(path)
    es = bank.es.Population(np.zeros(W), np.random.default_rng([SEED, 127]), .65, 20)
    history = []
    for epoch in range(EPOCHS):
        d = batch(SEED+epoch)
        w = np.vstack([es.proposals(), es.mean, np.zeros(W)])
        y = run(d, valid(w, role), "frozen" if role == "fixed" else "carry")
        quality = objective(y).mean(axis=(1, 2))
        history.append([*quality[-2:], max(quality[:-2]), es.scale,
                        *scores(y[-2]), *scores(y[-1])])
        es.update(quality[:-2])
        if (epoch+1) % 40 == 0:
            print(role, epoch+1, np.round(np.sum(history[-40:], axis=0), 2),
                  round(process_time()-t, 2), flush=True)
    with path.open("xb") as f:
        np.savez_compressed(f, pins=json.dumps(files()), weights=valid(es.mean, role),
                            history=history, cpu=process_time()-t)


def load(role):
    with np.load(ROOT/(role+".npz"), allow_pickle=False) as data:
        assert files() == json.loads(str(data["pins"]))
        assert data["history"].shape == (EPOCHS, 14)
        return data["weights"], float(data["cpu"])


if __name__ == "__main__":
    for name in sys.argv[1:]:
        train(name)
