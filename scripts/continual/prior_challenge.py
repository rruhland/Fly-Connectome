"""CL1752. Test delay uncertainty with the same variance budget as an untrained prior."""
from contextlib import nullcontext
import gzip
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from . import ready_credit as primary, ready_credit_parts as parts


ROOT = Path("artifacts/cl1752_prior_challenge")
LOCK = "4d43cbecb0239a9d4322bc2c5c12810143f516119e5cefb76aaa018c5e5b50e9"
ROLES = ("cold", "table", "prior", "generic", "delay", "gain", "shape", "frozen", "fixed_delay")
PAIRS = ((1, 0), (1, 2), (1, 7), (4, 0), (4, 1), (4, 3), (4, 5), (4, 6), (4, 8), (6, 0))


def uncertainty(h, kind):
    h = np.asarray(h, dtype=float)
    if h.shape != (8,) or not np.isfinite(h).all() or not np.any(h):
        raise ValueError("Expected a nonzero eight-tap impulse")
    if kind == "delay":
        direction = np.r_[0., h[:-1]] - np.r_[h[1:], 0.]
    elif kind == "gain":
        direction = h
    else:
        raise ValueError(kind)
    scale = 8 * 4 * primary.STEP**2
    return np.outer(direction, direction) * scale / (direction @ direction)


def states(source, row, constants):
    u, q = primary.ready(row)
    cold = source.source.prior({}, "cold")
    prior = source.run.start(1)[0]
    raw = np.stack((np.r_[cold["mean"], np.array(cold["P"]).ravel()], prior))
    matched = parts.initialize(source.train, u, q, raw, constants[1])
    for key, actor in (("cold", matched[0]), ("prior", prior),
                       ("table", matched[-1]), ("frozen", matched[-1])):
        np.testing.assert_array_equal(source.state(row, key, prior, constants), actor)
    mean = raw[0, :24].reshape(3, 8)
    def simple(kind):
        cov = np.stack([uncertainty(h, kind) for h in mean])
        w = source.train.condition(u, q, mean, cov)
        return np.r_[w.ravel(), raw[0, 24:]]
    delay = simple("delay")
    return np.stack([matched[0], matched[-1], prior, raw[0], delay, simple("gain"),
                     matched[4], matched[-1], delay])


def load(source, index, mode, files):
    path = source.path(index, mode)
    cost = source.ROOT / f"cost-{mode}-{index}.json"
    files.extend((path, cost))
    meta = json.loads(cost.read_bytes())
    assert source.base.src.pins(list(map(Path, meta["pins"]))) == meta["pins"]
    assert meta["curves"] == source.curves(index)
    row, = json.loads(gzip.decompress(path.read_bytes()))
    assert row["offer"] == 0 and row["seed"] == 175001 + 9*index
    return row


def mechanical_start(source, archive, constants, index, row):
    """Grade from one verified free-flight state after 16 matched passive frames."""
    sim, g = archive.sim, index % 4
    ec = sim.base
    execute = subprocess.check_output
    result = []
    def dispatch(args, **kwargs):
        if args == ["node", ec.SCRIPT]:
            args = ["node", str(archive.JS)]
        return execute(args, **kwargs)
    def design(r, _):
        u = [t["issued"] for t in r["trace"]]
        assert not r["trace"][16]["started"]
        return dict(cuts=[dict(cut=16)], n=r), dict(
            commands=u, origin=r["prefix"]["origin"], edits=[dict(cut=16, options=[u[16:17]])],
            before=[t["issued"] for t in r["warm"]+r["idle"]+r["prefix"]["prep"]])
    def record(world, read, _, r):
        state = sim.reach.pack(world, r, r["trace"][16], 16)
        assert read == 1 and not state["hits"]
        p = np.r_[sim.parameters(r, state, constants, "online", g), world.spin, world.mu]
        a = np.array(source.curves(index)[0])
        if ec.play.job.run.alternate(g):
            a = a[[1, 0, 2]]
        p[31:58] = (a * p[39:58:9, None]).ravel()
        result.append(p)
    with source.condition(index, "table", []) as ctx:
        adapter = SimpleNamespace(setup=lambda _: nullcontext(), offers=ctx.play.offers)
        with (patch.multiple(ec, run=adapter, design=design, evaluate=record),
              patch.object(subprocess, "check_output", dispatch)):
            ec.build(g, [row], [None])
    p, = result
    return p


def film(index, p, row, actor, sim):
    track = row["trace"][16:]
    pos = np.array([t["issued"] for t in track]) / primary.STEP
    assert np.array_equal(pos, np.rint(pos))
    start = next((k for k, t in enumerate(track) if t["started"]), None)
    stop = next((k for k, t in enumerate(track) if t["stopped"]), len(track))
    return dict(seed=row["seed"], group=index % 4, offer=0, history="constant", player=actor,
                params=p.tolist(), start=start, stop=stop, tape=pos.astype(int).tolist(),
                expected=sim.values(row["contacts"]))


def score(source, row, f, bank, weights, play, sim, owner):
    base = source.train
    p = np.array(f["params"])
    e = base.films.film.example(f, row, "recent", weights)
    setup = base.fit.law.calibration("constant", p[109], 2., 0.)
    e.update(p=[p], setup=setup)
    x = np.repeat(base.fit.baseline(e)[None], len(bank), axis=0)
    work = bank.copy()
    moving = play(p, e, x[:-2], work[:-2])
    fixed = play(p, e, x[-2:], work[-2:], learning="fixed")
    cmd, position = (np.vstack(pair) for pair in zip(moving, fixed, strict=True))
    np.testing.assert_array_equal(work[-2:], bank[-2:])
    actor = ROLES.index(owner)
    np.testing.assert_array_equal(cmd[actor], e["tape"], err_msg=str(f["seed"]))
    saved = np.array([r["encoder"] for r in row["trace"][16:]]) / primary.STEP
    np.testing.assert_array_equal(np.floor(position[actor]/primary.STEP+.5), saved)
    base.fit.motor.check_commands(e, cmd)
    low, stop = f["start"], f["stop"]
    opening = None
    if low is not None:
        end = min(low + 5, stop, len(saved)-1)
        du = np.diff(cmd[actor, low-1:end, 1:4], axis=0)
        enc = saved[low:end+1]
        opening = dict(du=du, enc=enc, mae=primary.errors(bank[:, :24], du, enc))
        turns, issued, tail = base.motion.motion(e, position, cmd)[1:]
    else:
        turns, issued, tail = [np.zeros(len(bank), int)] * 3
    grades = []
    for phase in range(-6, 7):
        h = sim(base.fit.timing.desynchronize(p, phase), cmd, setup)
        if phase == 0:
            np.testing.assert_allclose(h[actor, h[actor, :, 3] > 0, :5],
                                       np.array(f["expected"]).reshape(-1, 5), rtol=0., atol=1.e-7)
        grades.append([base.run.fit.prev.count(h, e["deadline"], mm) for mm in (45, 50)])
    n, high = np.array(grades).transpose(1, 0, 2)
    if low is None:
        assert not np.any(n)
    diff = {f"{ROLES[a]}-{ROLES[b]}": primary.compare_prefix(a, b, low, stop, cmd, position)
            for a, b in PAIRS}
    return dict(seed=f["seed"], owner=owner, start=low, stop=stop, opening=opening,
                turns=turns, issued=issued, tail=tail, tail_n=max(0, min(15, len(saved)-stop-1)),
                hits=n[6], high=high[6], floor=n.min(0), strong=high.min(0),
                phases=n, high_phases=high, pitch=cmd[:, :, 1:4].astype(int), divergence=diff)


def block(source, archive, index, files, constants, mechanics, weights, play, sim):
    rows = {m: load(source, index, m, files) for m in source.MODES}
    r = rows["table"]
    bank = states(source, r, constants)
    for key, row in rows.items():
        for field in ("seed", "sign", "level", "angle", "warm", "idle", "prefix"):
            assert row[field] == r[field], (index, key, field)
        for t in range(17):
            for field in ("issued", "encoder", "measured", "started", "obs"):
                assert r["trace"][t][field] == row["trace"][t][field], (index, key, field, t)
        start = bank[ROLES.index(key), :24].reshape(3, 8)[:, :3].sum(1)
        nj = next((x["choice"] for x in row["trace"] if x["choice"]), None)
        if nj is not None:
            np.testing.assert_allclose(nj["body"], start, atol=1.e-12, rtol=0)
    p = mechanical_start(source, archive, mechanics, index, r)
    out = {}
    for name in ("cold", "table"):
        data = film(index, p, rows[name], name, archive.sim)
        out[name] = score(source, rows[name], data, bank, weights, play, sim, name)
    u, q = primary.ready(r)
    return dict(index=index, seed=r["seed"], ready_u=u, ready_q=q, initial=bank[:, :24],
                params=p, **out)
