"""CL1758. Independent first starts with the CL1752 uncertainty ablation."""
from contextlib import contextmanager
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import table_observer as previous, prior_challenge_active as active
from . import prior_challenge_boundary as boundary
from .table_observer import base, setup, run, train, JS


ROOT = Path("artifacts/cl1758_shape_trial")
FIRST = 175801
LOCK = "f7b20cf0dc0cd23d624f39a7b1b757cd0fd6d939dd41775306e002776f5bd862"
MODES = ("cold", "shape", "boundary", "frozen")


def curves(index):
    """The evaluator chooses the transient. The final gain stays calibrated."""
    rng = np.random.default_rng(1758500 + index)
    block, g = divmod(index, 4)
    slow = np.full(3, (g < 2) != bool(block % 2))
    if block == 2:
        slow[(g + 1) % 3] ^= True

    def response(w, lag, z):
        t = w[:, None] * np.maximum(0., np.arange(1, 10)-lag[:, None])
        k = np.sqrt(1.-z*z)[:, None]
        z = z[:, None]
        return 1.-np.exp(-z*t)*(np.cos(k*t)+z*np.sin(k*t)/k)

    w = np.where(slow, rng.uniform(.65, 1.08, 3), rng.uniform(1.23, 2.19, 3))
    lag = np.where(slow, rng.uniform(.70, 1.63, 3), rng.uniform(.0, .55, 3))
    y = response(w, lag, rng.uniform(.44, .94, 3))
    if block in (1, 2):
        secondary = response(rng.uniform(1.03, 2.46, 3), rng.uniform(.22, 1.62, 3),
                             rng.uniform(.26, .56, 3))
        y += rng.uniform(.14, .32, (3, 1)) * (secondary - y)
    y[:, -1] = 1.
    return [y.tolist(), y.tolist()]


def profile(index):
    block, g = divmod(index, 4)
    rng = np.random.default_rng(1758100 + index)
    angle = (-1)**(g + block) * rng.uniform(.7, 3.8)
    height = int(rng.integers(204, 270))
    position = (rng.uniform(-.008, .008), rng.uniform(-.008, .008), rng.uniform(-2.9, 2.9))
    age = rng.uniform(.002, .024)
    levels = ((.62, .78), (.60, .80), (.62, .78))
    level = None if block >= 3 else levels[block][int((g in (0, 3)) != (block == 1))]
    return angle, height, position, age, level


def launch(seed):
    rng = np.random.default_rng(1758200 + seed)
    return rng.uniform(-.066, .066), np.r_[rng.uniform(-12., 12.), rng.uniform(-4., 4., 2)]


@contextmanager
def config(index):
    a, h, pos, age, level = profile(index)
    with (patch.multiple(setup, FIRST=FIRST+index-9*(index % 4), ANGLES=((a, a),)*4,
                         HEIGHTS=[[h]*9 for _ in range(4)], AGE=(age,)*4,
                         placement=lambda g: pos, curves=lambda g: curves(index), launch=launch),
          patch.object(base, "level", lambda g, j: None if j == 8 else level), setup.config()):
        yield


def state(initial, mode):
    if mode in ("shape", "frozen"):
        return active.shape(initial, mode, run.start(1)[0], None)
    if mode == "cold":
        return previous.state(initial, mode, None, None)
    if mode != "boundary":
        raise ValueError(mode)
    u, q = active.primary.ready(initial)
    raw = previous.source.prior({}, "cold")
    mean = np.array(raw["mean"]).reshape(3, 8)
    w = train.condition(u, q, mean, np.stack([boundary.boundary()]*3))
    return np.r_[w.ravel(), np.array(raw["P"]).ravel()]


def path(index, mode):
    return ROOT / f"{mode}-{index}.json.gz"


@contextmanager
def condition(index, mode, receipts, log=None):
    assert 0 <= index < 14 and mode in MODES and (index < 12 or mode == "shape")
    g = index % 4
    with config(index), setup.condition(g, "prior", receipts, log) as ctx:
        episode = ctx.play.episode
        key, (side, _), wrist, offset = ctx.play.offers(g)[0]
        assert key[0]["seed"] == FIRST+index and key[3] == 0
        offers = [(key, (side, FIRST+index), wrist, offset)]

        @contextmanager
        def wrap(engine, *args):
            pending = None
            def send(header, sample):
                nonlocal pending
                if sample is not None and pending is not None:
                    sample = dict(sample, fromReady=pending)
                    pending = None
                return engine(header, sample)
            with episode(send, *args) as data:
                initial = data[0]
                start = state(initial, mode)
                pending = dict(state=start.tolist(), freeze=mode == "frozen")
                initial["local_body"][:] = start[:24].reshape(3, 8)[:, :3].sum(1).tolist()
                yield data
                assert pending is None

        with patch.multiple(ctx.play, offers=lambda _: offers, path=lambda _: path(index, mode),
                            episode=wrap, SCRIPT=JS.stem):
            yield ctx


def sources():
    return [*setup.inputs(), Path(__file__), JS, ROOT/"PROTOCOL.md", previous.TRAIN,
            *(Path(m.__file__) for m in (previous, previous.source, previous.source.source, active,
              active.primary, boundary, train, train.previous, base.prev)),
            JS.with_name("stopping_play.cjs"), JS.with_name("position_response.cjs")]


def generate(i, mode, pin):
    before = base.gap.job.base.cpu()
    assert not path(i, mode).exists()
    receipts, log = [], []
    with condition(i, mode, receipts, log) as ctx:
        ctx.play.generate(i % 4)
    assert len(receipts) == len(log) == 1
    with (ROOT/f"cost-{mode}-{i}.json").open("x") as f:
        json.dump(dict(cpu=base.gap.job.base.cpu()-before, pins=pin | base.src.pins([path(i, mode)]),
                       receipts=receipts, log=log), f, allow_nan=False)
        f.write("\n")
    row, = json.loads(gzip.decompress(path(i, mode).read_bytes()))
    expiry = next((t["i"] for t in row["trace"] if t["stopped"]), 60)/30
    scores = []
    for mm in (45, 50):
        n = 0
        for c in row["contacts"][1:]:
            if c["speed"] <= .05 or c["rise"] < mm/1000 or c["time"] >= expiry:
                break
            n += 1
        scores.append(n)
    print("progress", i, mode, row["seed"], scores, base.gap.job.base.cpu(), flush=True)


if __name__ == "__main__":
    assert sha256((ROOT/"PROTOCOL.md").read_bytes()).hexdigest() == LOCK
    pins = base.src.pins(sources())
    for index in range(int(sys.argv[1]), int(sys.argv[2])):
        for name in (MODES if index < 12 else ("shape",)):
            generate(index, name, pins)
