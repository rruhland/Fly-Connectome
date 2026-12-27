"""CL1686. Exhaustive retention interventions with a shared direct motor."""
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from . import retained_effect as memory, retained_effect_film as film
from . import contact_span_screen as span
from .contact_span import prior, motor, src, ref, run, law, fork, timing

ROOT = film.ROOT
MODES = ('carry', 'reset', 'fixed', *memory.RULES)
PLAN = '99c10ac06e35a701b3f921b578671c617490343e4e5e1b2b58f422fe92f5d16c'
TREES = ('cumulative', 'slot')


def actions(e, fit):
    a, b = prior.repertoire()
    leaf = fit['tree']
    assert 'children' not in leaf
    revised = e['cut'] < e['stop'] and e['ratio'] > fit['threshold']
    return prior.rates(e, a[[leaf['a']]], b[[leaf['b'][int(revised)]]])


def branch(play, e, fit, incoming, base):
    p = e['p'][0]
    x = actions(e, fit)
    after = incoming.copy()
    u, q = play(p, e, np.repeat(x, len(after), axis=0), after, detail=True)
    fixed, obs = play(p, e, x, base.copy(), learning='fixed', detail=True)
    np.testing.assert_array_equal(u[len(after)//2-1], e['tape'])
    start = e['r']['start']
    if start is None:
        lessons = np.repeat(base, len(after), axis=0)
        np.testing.assert_array_equal(after, incoming)
    else:
        # Include rounded observations after stopping through the end of the
        # recorded trace. The offline settling extension is excluded.
        enc = q[:, start:, 6:]
        np.testing.assert_array_equal(enc, run.STEP*np.floor(.5+q[:, start:, :3]/run.STEP))
        delta = run.STEP*np.diff(u[:, start-1:-1, 1:4], axis=1)
        np.testing.assert_allclose(memory.update(incoming, delta, enc), after,
                                   rtol=0, atol=1.e-9)
        lessons = memory.update(np.repeat(base, len(after), axis=0), delta, enc)
    u, q = np.concatenate([u, fixed]), np.concatenate([q, obs])
    motor.check_commands(e, u)
    return u, q, after, lessons


def grade(sim, e, u, carry):
    p = e['p'][0]
    def count(y, mm=45):
        return run.fit.prev.count(y, e['deadline'], mm)
    y = sim(p, u, e['setup'])
    target = np.array(e['r']['expected']).reshape(-1, 5)
    np.testing.assert_allclose(y[carry, y[carry, :, 3] > 0, :5], target, atol=1.e-7, rtol=0)
    timed = [count(sim(timing.desynchronize(p, k), u, e['setup'])) for k in (-6, 6)]
    n = count(y)
    if not e['frames']:
        assert not n.any()
    return dict(hits=n, low=count(y, 40), high=count(y, 50),
                earlier=timed[0], later=timed[1], floor=np.minimum(n, np.minimum(*timed))), y


def detail(e, u, q, y, selected, scores):
    p = e['p'][0]
    start = e['r']['start']
    ref_idx = selected['carry']
    data, motions = {}, {}
    for key, i in selected.items():
        differs = np.flatnonzero((u[i] != u[ref_idx]).any(1))
        if len(differs):
            d = differs[0]
            assert start <= d < e['stop']
            np.testing.assert_array_equal(q[i, :d+1, :3], q[ref_idx, :d+1, :3])
        else:
            np.testing.assert_array_equal(y[i], y[ref_idx])
        item = dict(first_difference=int(d-start) if len(differs) else None,
                    contacts=y[i, 1:4, :4].tolist(),
                    **{name: int(a[i]) for name, a in scores.items()})
        if start is not None:
            command = u[i].tobytes()
            if command not in motions:
                np.testing.assert_allclose(q[i, :, :3], run.audit.archive.measured(p, u[i])[:-1, 1:4],
                                           atol=1.e-9, rtol=0)
                motions[command] = run.audit.motion(p, u[i], start, e['stop'])
            item.update(motion=motions[command], pitch=u[i, start:e['stop'], 1:4].astype(int).tolist())
        data[key] = item
    return data


def history(play, sim, batch, fit):
    base = run.start(1)
    cumulative, slot, wrong = [base.copy() for _ in range(3)]
    paths = dict.fromkeys(memory.RULES, 0)
    stored = dict.fromkeys(memory.RULES)
    values = dict.fromkeys(memory.RULES)
    rows = []
    for j, e in enumerate(batch):
        r = e['r']
        n = 1 << j
        assert j == r['offer'] and len(slot) == len(cumulative) == n
        selected = dict(carry=n-1, reset=0, fixed=2*n+1)
        selected.update({k: 2*n if k == 'wrong' else n+paths[k] for k in memory.RULES})
        incoming = np.concatenate((cumulative, slot, wrong))
        u, q, after, lessons = branch(play, e, fit, incoming, base)
        scores, y = grade(sim, e, u, selected['carry'])
        table = detail(e, u, q, y, selected, scores)
        for k, i in selected.items():
            if j == 0 and k != 'fixed':
                np.testing.assert_array_equal(u[i], u[0])
            if k not in memory.RULES:
                continue
            variance = float(memory.uncertainty(lessons[i])) if e['frames'] else None
            write = memory.replace(k, values[k], variance)
            table[k].update(source=stored[k], incoming_variance=values[k],
                            candidate_variance=variance, write=write, path=paths[k])
            if write:
                paths[k] += n
                stored[k], values[k] = j, variance
                if k == 'wrong':
                    wrong[0] = lessons[i]
                    span.swap(wrong[0])
        trees = {k: {metric: a[i*n:i*n+n].tolist() for metric, a in scores.items()}
                 for i, k in enumerate(TREES)}
        rows.append(dict(seed=r['seed'], panel=e['panel'], group=r['group'], offer=j, level=e['p'][0][109],
                         start=r['start'], stop=e['stop'], trace_end=len(e['tape']),
                         table=table, trees=trees))
        cumulative = memory.expand(cumulative, after[:n])
        slot = memory.expand(slot, lessons[n:2*n] if e['frames'] else slot)
    return rows


def summary(rows):
    stats = {}
    for mode in MODES:
        table = [r['table'][mode] for r in rows]
        v = np.array([a['hits'] for a in table])
        first = [a['first_difference'] for a in table if a['first_difference'] is not None]
        group, offer, level = (np.array([r[k] for r in rows]) for k in ('group', 'offer', 'level'))
        movement = [a['motion'] for a in table if 'motion' in a]
        entry = dict(hits=int(v.sum()), active=len(movement), median=float(np.median(v)),
                     reached=[int(sum(v >= k)) for k in (1, 2, 3, 4, 8)],
                     by_offer=[int(v[offer == j].sum()) for j in range(6)],
                     by_group=[int(v[group == j].sum()) for j in range(4)],
                     by_level=[int(v[level == a].sum()) for a in (.62, .78)],
                     changed=len(first), initial=first.count(0),
                     peak_hold=max(m['hold_deg'] for m in movement),
                     **{k: sum(t[k] for t in table) for k in ('low', 'high', 'earlier', 'later', 'floor')})
        for side in ('issued', 'measured'):
            entry[side] = dict(rapid=sum(t[side]['rapid'] for t in movement),
                               reversals=sum(t[side]['reversals'] for t in movement),
                               **{k: float(np.median([t[side][k] for t in movement]))
                                  for k in ('speed', 'jerk_per_speed')})
        for key in ('carry', 'reset', 'fixed'):
            base = np.array([r['table'][key]['hits'] for r in rows])
            d = v-base
            entry['vs_'+key] = dict(gain=int(d.clip(min=0).sum()), lost=int((-d).clip(min=0).sum()),
                lost_first=[r['seed'] for i, r in enumerate(rows) if base[i] and not v[i]],
                changes=[[r['seed'], int(x)] for r, x in zip(rows, d, strict=True) if x],
                omit=[int(d[group != i].sum()) for i in range(4)])
        stats[mode] = entry
    return stats


def authority(rows):
    return {tree: {score: memory.limits(
        [r['trees'][tree][score] for r in rows], [r['table']['carry'][score] for r in rows])
        for score in ('hits', 'floor', 'high')} for tree in TREES}


def main():
    plan = ROOT/'PROTOCOL.md'
    assert sha256(plan.read_bytes()).hexdigest() == PLAN
    files = [plan, Path(__file__), Path(memory.__file__), Path(span.__file__),
             Path(prior.__file__), Path(motor.__file__), Path(timing.__file__),
             Path(motor.check_commands.__code__.co_filename), *run.sources()]
    rows, stats, ceilings = [], {}, {}
    with run.runtime() as play, law.runtime(fork) as sim:
        for panel, source in film.PANELS.items():
            path = source.ROOT/'fit.json'
            files.append(path)
            fit = json.loads(path.read_bytes())
            ceilings[panel] = []
            for g, batch in enumerate(film.histories(files, panel)):
                results = history(play, sim, batch, fit)
                check = source.ROOT/f'check-{g}.json'
                files.append(check)
                key = 'carry' if panel == 'shared' else 'tree'
                assert [r['table']['carry']['hits'] for r in results] == [
                    r[key]['hits'] for r in json.loads(check.read_bytes())['rows'][:6]]
                rows.extend(results)
                ceilings[panel].append(authority(results))
            stats[panel] = summary([r for r in rows if r['panel'] == panel])
            print(panel, {k: v['hits'] for k, v in stats[panel].items()}, ref.job.cpu(), flush=True)
    assert len(rows) == len({r['seed'] for r in rows}) == 48
    record = dict(rows=rows, stats=stats, ceilings=ceilings, pins=src.pins(files), cpu=ref.job.cpu())
    with (ROOT/'results.json.gz').open('xb') as f:
        f.write(gzip.compress(json.dumps(record, allow_nan=False).encode(), mtime=0))


if __name__ == '__main__':
    main()
