"""CL1759. Retain different successful joint feedback policies during practice."""
import gzip
from hashlib import sha256
from itertools import islice
import json
from pathlib import Path

import numpy as np

ROOT = Path("artifacts/cl1759_lift_archive")
SOURCE = ROOT.parent/"cl1755_strike_lookup/results.json.gz"
LOCK = "8f9ac82841d883019233f05129261f584b5ac72755c83c2f915bca959f5494f3"
OLD = "65a4fa3bd948eb194062cbf7f3e986dda0f3f99e9514883f72b6db2d43cb8b3c"
FIT = ROOT/"fit.json.gz"


def key(state):
    """Ready-only step response, axis by read."""
    return np.cumsum(np.asarray(state)[:24].reshape(3, 8), axis=1)


def select(keys, advantages, now):
    """The first policy is unmodified. Return pooled, local and reflected indices."""
    if keys.shape != (len(advantages), 3, 8) or now.shape != (3, 8):
        raise ValueError("Expected an eight-read key per pitch axis")
    mean = advantages.mean(axis=0)
    queries = np.stack((now, 2*keys.mean(axis=0)-now))
    d = ((queries[:, None]-keys)**2).mean(axis=(2, 3))
    w = np.exp(-.5*(d-d.min(axis=1, keepdims=True))/.15**2)
    w /= w.sum(axis=1, keepdims=True)
    values = np.vstack((mean, .85*(w@advantages)+.15*mean))
    return values.argmax(axis=1), values


def rates(x, policies):
    """The CL1608 kernel evaluates issued rate and target error on each read."""
    if policies.shape[1:] != (4, 3) or x.shape[1:] != (35,):
        raise ValueError("Expected four gains per joint and CL1608 inputs")
    z = np.broadcast_to(x, (len(policies), *x.shape)).copy()
    drive = np.tanh(x[:, 2::11]/6.)
    z[:, :, 2::11] += policies[:, None, 0]*drive.clip(min=0)
    z[:, :, 2::11] += policies[:, None, 1]*drive.clip(max=0)
    z[:, :, 5::11] += policies[:, None, 2]
    z[:, :, 7::11] += policies[:, None, 3]
    return z


def replay_score(n, high, motion, w):
    """Array axes are example, timing and policy, with nominal in the middle."""
    score = n+.8*high+1.2*(n > 0)
    reward = .3*score[:, 1]+.3*score.mean(axis=1)+.4*score.min(axis=1)
    delta = reward-reward[:, :1]
    return (delta+delta.clip(max=0)-.6*(motion-motion[:, :1])
            -.003*(w*w).mean(axis=(1, 2)))


def compete(archive, w, advantages, descriptor):
    """One incumbent per movement cell. Preserve an earlier law on exact ties."""
    cells = np.rint(descriptor/2).clip(-3, 3).astype(int)
    for i, value in enumerate(advantages.mean(axis=0)):
        cell = tuple(map(int, cells[i]))
        if cell not in archive or value > archive[cell]["value"]:
            archive[cell] = dict(cell=cell, value=value, descriptor=descriptor[i].copy(),
                                 gains=w[i].copy(), advantages=advantages[:, i].copy())


def emit(rng, archive, step):
    zero = np.zeros((1, 4, 3))
    parents = np.repeat(zero, 32, axis=0)
    if archive:
        values = list(archive.values())
        parents[:12] = max(values, key=lambda x: x["value"])["gains"]
        for i in range(12, 32):
            parents[i] = values[rng.integers(len(values))]["gains"]
    noise = .7*rng.normal(size=parents.shape)+.7*rng.normal(size=(32, 4, 1))
    noise *= rng.uniform(.55, 1.8, (32, 1, 1))*(.84**step)
    return np.concatenate((zero, parents+noise, parents-noise)).clip(-6., 6.)


def response(p, rng):
    """Evaluator-only transient law, preserving the actuator's final gain."""
    alt = p.copy()
    y = alt[31:58].reshape(3, 9)
    freq = rng.uniform(.55, 2.3, (3, 1))
    z = rng.uniform(.50, .94, (3, 1))
    lag = rng.uniform(0., 1.8, (3, 1))
    t = freq*np.maximum(0., np.arange(1, 9)-lag)
    k = np.sqrt(1.-z*z)
    y[:, :-1] = y[:, -1:]*(1.-np.exp(-z*t)*(np.cos(k*t)+z*np.sin(k*t)/k))
    return alt


def records(study, files, training):
    base = study.base
    protocol = ROOT/"PROTOCOL.md"
    assert sha256(protocol.read_bytes()).hexdigest() == LOCK
    assert sha256(SOURCE.read_bytes()).hexdigest() == OLD
    data = json.loads(gzip.decompress(SOURCE.read_bytes()))
    assert base.src.pins(list(map(Path, data["pins"]))) == data["pins"]
    files.extend([Path(__file__), protocol, SOURCE, base.fit.FIT, study.source.TRAIN,
                  *base.run.sources(), *(Path(m.__file__) for m in
                  (study, study.ref, study.source, base, base.fit, base.fit.timing, base.fit.prior,
                   base.fit.motor, base.films, base.films.film, base.motion, base.src))])
    constants = study.source.learned()
    dep = np.array(json.loads(base.run.BASE.read_bytes())["models"]["free"]["w"])
    rng = np.random.default_rng(175900)
    lo, hi = (0, 72) if training else (72, 160)
    for (panel, f, row), old in zip(islice(study.streams(files), lo, hi),
                                   data["rows"][lo:hi], strict=True):
        assert panel == old["panel"] and f["seed"] == old["seed"]
        assert (panel <= 1693) == training
        p = np.array(f["params"])
        e = base.films.film.example(f, row, "recent", dep)
        e.update(setup=base.fit.law.calibration("constant", p[109], 2., 0.))
        x = base.fit.baseline(e)
        state = study.source.state(row, "table", None, constants)
        np.testing.assert_array_equal(state[:24], old["initial"][0])
        if training and not len(x):
            continue
        yield e, p, x, state, old
        if training:
            alt = response(p, rng)
            u, q = base.evidence(alt, row, False)
            np.testing.assert_array_equal(u[:-1], study.ref.ready(row)[0])
            state = base.initial(u[:-1], q[:-1], constants)[4]
            yield e, alt, x, state, None


def check(base, e, u):
    k, end = e["r"]["start"], e["stop"]
    if k is None or end < len(e["tape"]):
        base.fit.motor.check_commands(e, u)
    else:
        assert abs(u).max() <= 34 and abs(u[:, :, 1:4]-e["origin"]).max() <= 34
        assert abs(np.diff(u, axis=1)).max() <= 8
        assert np.all(abs(np.diff(u[:, k-2:end, 1:4], n=2, axis=1)) <= e["x"][:, :1])


def grades(base, sim, p, e, u, times):
    rows = []
    for t in times:
        y = sim(base.fit.timing.desynchronize(p, t), u, e["setup"])
        rows.append([base.run.fit.prev.count(y, e["deadline"], mm) for mm in (45, 50)])
    return np.stack(rows, axis=1)


def evaluate(base, play, sim, examples, w):
    costs, marks, outcomes = [], [], []
    for e, p, x, state, old in examples:
        u, q = play(p, e, rates(x, w), np.repeat(state[None], len(w), axis=0))
        check(base, e, u)
        n = grades(base, sim, p, e, u, (-6, 0, 6))
        if old is not None:
            np.testing.assert_array_equal(u[0, :, 1:4], old["pitch"][0])
            for label, row in zip(("phases", "high_phases"), n, strict=True):
                np.testing.assert_array_equal(row[:, 0], np.asarray(old[label])[::6, 0])
        outcomes.append(n)
        costs.append(base.motion.motion(e, q, u)[0])
        ticks = np.minimum(e["r"]["start"]+np.array([3, 7]), e["stop"]-1)
        pos = u[:, ticks, 1:4].mean(axis=2)
        marks.append(pos-pos[:1])
    n, high = np.stack(outcomes, axis=1)
    delta = replay_score(n, high, np.stack(costs), w)
    assert np.isfinite(delta).all() and (delta[:, 0] == 0).all()
    return delta, np.mean(marks, axis=0), n[:, 1].sum(axis=0)


def write(path, value):
    payload = json.dumps(value, default=lambda v: v.tolist(), allow_nan=False).encode()
    with path.open("xb") as out:
        out.write(gzip.compress(payload, mtime=0))


def main():
    from . import strike_lookup as study
    base = study.base
    cpu = base.run.audit.archive.cpu_time
    files = []
    examples = list(records(study, files, True))
    keys = np.stack([key(state) for _, _, _, state, _ in examples])
    rng = np.random.default_rng(175901)
    archive, log = {}, []
    with base.fit.runtime() as (play, sim):
        for step in range(10):
            w = emit(rng, archive, step)
            delta, descriptor, hits = evaluate(base, play, sim, examples, w)
            compete(archive, w, delta, descriptor)
            best = delta.mean(axis=0).argmax()
            record = dict(round=step+1, cells=len(archive), value=delta[:, best].mean(),
                          original=hits[0], hits=hits[best], cpu=cpu())
            log.append(record)
            print(record, flush=True)
            if cpu() > 105:
                break
    training = [dict(seed=e["r"]["seed"], synthetic=old is None, response=p[31:58],
                     key=k) for (e, p, _, _, old), k in zip(examples, keys, strict=True)]
    write(FIT, dict(training=training, archive=list(archive.values()), log=log,
                    cpu=cpu(), pins=base.src.pins(files)))


if __name__ == "__main__":
    main()
