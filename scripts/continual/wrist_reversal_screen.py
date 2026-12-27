"""CL1828. Exact wrist interventions on earlier camera films, plus timing policy screens."""
import json
from pathlib import Path

import numpy as np

from .wrist_reversal_fit import FIT, ROOT, PROTOCOL, features, practice, motor, previous
from .context_reuse_play import base, old, src

pair = base.pair
PANEL = previous.ROOT/"results.json.gz"
DELAY = (2, 4)
REPLAY = ROOT/"screen.json.gz"


def weights():
    data = json.loads(FIT.read_bytes())
    assert src.pins(list(map(Path, data["pins"]))) == data["pins"]
    return np.asarray(data["w"])


def tape_intervention(x, increments, origin):
    """Evaluator only. Use the same recorded increments, subject to the ordinary limiter."""
    actions = {}
    assert increments.shape == (len(x), 3)
    wrist = increments[:, 2]
    pos = np.cumsum(wrist)
    reserve = 34.+np.minimum(pos, pos+origin[2])
    candidates = np.flatnonzero((wrist[1:] > 0) & (reserve[:-1] == 0))+1
    release = int(candidates[0]) if len(candidates) else len(x)
    for d in DELAY:
        for name, k in (("shift", 0), ("wait", release)):
            change = x.copy()
            change[:, 2:] = 0.
            # Cancel the internal .32*v-.10*u term for replay only.
            change[:, 4::11] = 2.40
            change[:, 5::11] = -2.56
            change[:, 2::11] = increments
            change[k:, 24] = np.r_[np.zeros(d), wrist[k:]][:len(x)-k]
            actions[f"{name}{d}"] = change
    return actions, release


def land(e):
    fit = base.player.fit
    law = np.array(json.loads(base.player.FIT.read_bytes())["w"])[None]
    return fit.apply(e, pair.fit.baseline(e), fit.basis(e), fit.projection(e["frames"]), law)[0]


def inputs():
    return [PROTOCOL, FIT, PANEL, Path(__file__), Path(features.__code__.co_filename), Path(motor.__file__),
            *previous.inputs(), Path(pair.__file__), Path(practice.common.__file__),
            Path(practice.common.base.motion.__file__), Path(old.__file__)]


def records(files):
    for group, count in (("original", 8), ("varied", 6)):
        for g in range(count):
            path = previous.ROOT/f"{group}-check-{g}.json.gz"
            files.append(path)
            check = pair.read(path)
            assert src.pins(list(map(Path, check["pins"]))) == check["pins"]
            for row in check["rows"]:
                if row["level"] >= .70:
                    continue
                source = previous.source(group, row["i"], "always")
                files.append(source)
                r, = pair.read(source)
                assert r["seed"] == row["seed"]
                yield group, g, row, r


def measure(e, p, u, q, sim, labels):
    practice.common.validate(e, u)
    hits = np.stack([sim(pair.fit.timing.desynchronize(p, k), u, e["setup"]) for k in range(-6, 7)])
    n, high = [np.stack([pair.run.fit.prev.count(a, e["deadline"], mm) for a in hits]) for mm in (45, 50)]
    start = e["r"]["start"]
    if start is None:
        first = e["stop"]
        measured, issued, tail = np.zeros((3, len(labels)))
    else:
        first = start
        _, measured, issued, tail = practice.common.base.motion.motion(e, q[:, :, :3], u)
    wrist = u[:, first-1:e["stop"], 3]
    actual = q[:, first-1:e["stop"], 2]
    out = {}
    for j, role in enumerate(labels):
        contacts = hits[6, j, 1:3, :4]
        valid = (contacts[:, 3] > 0) & (contacts[:, 3] < e["deadline"])
        lower = 34.+min(wrist[j].min(), wrist[j].min()-e["origin"][2])
        out[role] = dict(phases=n[:, j], high_phases=high[:, j], n=n[6, j], high=high[6, j],
                         floor=n[:, j].min(), strong=high[:, j].min(),
                         wrist=[wrist[j].min(), wrist[j].max()], lower=lower,
                         path=np.abs(np.diff(wrist[j])).sum(), travel=np.ptp(actual[j]),
                         bottom=int(wrist[j].argmin()), measured=measured[j],
                         issued=issued[j], tail=tail[j], changed=bool((u[j] != u[0]).any()),
                         contacts=[c if ok else None for c, ok in zip(contacts, valid)])
    return out, hits[6, 0]


def one(panel, g, row, r, feedback, coeff, constants, play, sim):
    state = old.audit.initial(r)["table"]
    i = row["i"]
    slot = base.study.slot(i)
    with previous.config(panel, i, "reset", feedback):
        p = old.mechanics(slot, r, constants)
        e = pair.example(slot, r, p, "active")
    times = motor.contrasts(coeff)
    y = motor.rates(e["x"], features(e, state), feedback, np.stack(list(times.values())))
    changes = dict(zip(times, y, strict=True))
    changes["landing"] = land(e)
    start = e["r"]["start"]
    k = start if start is not None else e["stop"]
    delta = np.diff(e["tape"][k-1:e["stop"], 1:4], axis=0)
    tapes, release = tape_intervention(e["x"], delta, e["origin"])
    changes.update(tapes)
    z = np.stack(list(changes.values()))
    u, q = play(p, e, z, np.repeat(state[None], len(z), axis=0), detail=True)
    np.testing.assert_array_equal(u[0], e["tape"])
    np.testing.assert_allclose(q[0, :, :3], [t["measured"][1:4] for t in r["trace"][16:]],
                               atol=1.e-8, rtol=0.)
    for j in range(len(changes)-len(tapes), len(changes)):
        np.testing.assert_array_equal(u[j, :, [0, 1, 2, 4]], u[0, :, [0, 1, 2, 4]])
    data, original = measure(e, p, u, q, sim, changes)
    np.testing.assert_allclose(original[original[:, 3] > 0, :5], np.asarray(e["r"]["expected"]).reshape(-1, 5),
                               atol=1.e-7, rtol=0.)
    for name in ("phases", "high_phases"):
        np.testing.assert_array_equal(data["old"][name], row["always"][name])
    ref = row["reset"]
    data["active_landing"] = {k:ref[k] for k in ("n", "high", "floor", "strong")}
    return dict(seed=r["seed"], panel=panel, group=g, active=start is not None, level=row["level"],
                origin=e["origin"], early=e["tape"][k-1, 1:4], release=release if release < len(z[0]) else None,
                motion=data)


def main():
    files = inputs()
    feedback, coeff = previous.load(), weights()
    constants = old.archive.sim.constants()
    rows = []
    with pair.runtime() as (play, sim):
        for args in records(files):
            rows.append(one(*args, feedback, coeff, constants, play, sim))
            if len(rows) % 4 == 0:
                print(len(rows), pair.cpu(), flush=True)
    assert len(rows) == 36
    base.write(REPLAY, dict(rows=rows, pins=src.pins(files), cpu=pair.cpu()))


if __name__ == "__main__":
    main()
