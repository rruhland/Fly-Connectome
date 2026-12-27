"""CL1674. Evaluator only. How often must the two arms make different choices?"""
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from . import motor_recourse_screen as screen, gentle_film, drop_timing
from .motor_recourse_screen import study, run, motor, law, fork, train, src, ref


ROOT = Path('artifacts/cl1674_action_evidence')
LOCK = '4a30521dff30a7c9d7e955415e820d9c9eae95d080ebef6112381d2ca20f3126'
TICKS = (-6, 0, 6)


def inputs():
    protocol = ROOT/'PROTOCOL.md'
    assert sha256(protocol.read_bytes()).hexdigest() == LOCK
    return [protocol, Path(__file__), *run.sources(), *(Path(m.__file__) for m in
            (study, screen, motor, train, train.alt, drop_timing)), motor.GFILE,
            Path(motor.check_commands.__code__.co_filename)]


def save(path, record):
    def convert(x):
        if isinstance(x, (np.ndarray, np.generic)):
            return x.tolist()
        raise TypeError(type(x))
    with path.open('xb') as out:
        out.write(gzip.compress(json.dumps(record, separators=(',', ':'), allow_nan=False,
                                           default=convert).encode(), mtime=0))


def histories(files):
    yield from screen.switch(files)
    yield from gentle_film.histories(files)


def choice_value(n):
    """Arm × opening × continuation. All alternatives share the same arrival."""
    if n.ndim != 3 or n.shape[0] != 2:
        raise ValueError("Expected a two-arm action grid")
    shared = n.sum(0)
    revise = n.max(2).sum(0)
    separate = n.max((1, 2))
    assert shared.max() <= revise.max() <= separate.sum()
    return dict(common=shared.max(), late=revise.max(), separate=separate.sum(),
                arms=separate, common_count=(shared == separate.sum()).sum(),
                opening_count=(revise == separate.sum()).sum(),
                both_pair=((n >= 2).all(0)).sum(), both_triple=((n >= 3).all(0)).sum())


def evaluate(play, sim, e, fit, bank):
    r = e['r']
    a = np.repeat(fit['early'], study.B, axis=0)
    b = np.tile(fit['late'], (study.A, 1))
    batch = study.rates(e, a, b)
    scores, choices, unique = [], [], []
    for p, m in zip((e['p'][0], train.alt.exchange(e['p'][0])), bank, strict=True):
        body = m[:24].reshape(3, 8)[:, :3].sum(1)
        pair = screen.choose(fit, *study.cues(e, body), 'flex')
        rows = np.repeat(m[None], len(batch), axis=0)
        u, _ = play(p, e, batch, rows)
        motor.check_commands(e, u)
        k = pair[0]*study.B + pair[1]
        m[:] = rows[k]
        choices.append(pair)
        key = u[:, r['start']:e['stop'], 1:4].reshape(len(u), -1).astype(np.int8)
        _, subset, back = np.unique(key, axis=0, return_index=True, return_inverse=True)
        reduced = u[subset]
        np.testing.assert_array_equal(reduced[back.reshape(-1)], u)
        unique.append(len(reduced))
        scored = []
        for t in TICKS:
            y = sim(drop_timing.desynchronize(p, t), reduced, e['setup'])
            n = run.fit.prev.count(y, e['deadline'])
            scored.append(n[back].reshape(study.A, study.B))
        scores.append(scored)
    n = np.array(scores)
    i, j = np.array(choices).T
    original = n[np.arange(2), :, i, j]
    return dict(seed=r['seed'], group=r['group'], offer=r['offer'], panel=e['panel'],
                level=e['p'][0][109], unique=unique, choices=choices, flex=original,
                nominal=choice_value(n[:, 1]), floor=choice_value(n.min(1)),
                timing_informed=n.max((2, 3)).sum(), timing_common=n.sum(1).max((1, 2)).sum(),
                grid=n)


def summary(rows):
    def part(k):
        data = [r[k] for r in rows]
        return dict(**{t: sum(d[t] for d in data) for t in ('common', 'late', 'separate')},
                    distinct=[r['seed'] for r in rows if r[k]['common'] < r[k]['separate']],
                    must_open=[r['seed'] for r in rows if r[k]['late'] < r[k]['separate']],
                    either_pair=sum(max(d['arms']) >= 2 for d in data),
                    both_pair=sum(min(d['arms']) >= 2 for d in data),
                    same_pair=sum(d['both_pair'] > 0 for d in data),
                    same_triple=sum(d['both_triple'] > 0 for d in data))
    return dict(active=len(rows), nominal=part('nominal'), floor=part('floor'),
                flex=np.sum([r['flex'] for r in rows], axis=0),
                timing_informed=sum(r['timing_informed'] for r in rows),
                timing_common=sum(r['timing_common'] for r in rows))


def main():
    files = inputs()
    fit = screen.model(files)
    rows = []
    with run.runtime() as play, law.runtime(fork) as sim:
        for history in histories(files):
            bank = run.start(2)
            for e in history:
                if e['frames']:
                    rows.append(evaluate(play, sim, e, fit, bank))
            print(len(rows), ref.job.cpu(), flush=True)
    assert len(rows) == 45
    stats = {k: summary([r for r in rows if r['panel'] == k]) for k in ('switch', 'gentle')}
    print(stats, flush=True)
    assert [s['flex'][0, 1] for s in stats.values()] == [24, 35]
    save(ROOT/'room.json.gz', dict(rows=rows, stats=stats, ticks=TICKS, cpu=ref.job.cpu(),
                                   pins=src.pins(files)))


if __name__ == '__main__':
    main()
