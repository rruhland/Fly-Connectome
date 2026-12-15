"""CL117. Predict before drop feedback, then learn completed six-tick windows."""
from pathlib import Path
from time import process_time

import numpy as np

from . import motion_memory as model
from .motion_memory import H, Memory, Stroke, quantize, references

ROOT = Path('artifacts/cl117_drop_motion')
DROPS = Path('artifacts/cl017_compact_switch')
STARTS = range(H, 121, H)
MODES = ('held', 'conditional')
ROLES = ('carry', 'frozen', 'cold', 'nearest', 'constant', 'reference', 'stationary')


def held_target(ref, action, limits):
    """The current action is issued. Assume no subsequent increments."""
    target = references(ref, action[None], limits)[1]
    return np.vstack([ref[:5], np.tile(target, (H, 1))])


def predictions(previous, current, plan, carry, frozen, cold):
    x, prior = model.features(previous[None], current[None], plan[None])
    query = x[0], prior[0], plan[-1]
    return np.stack([carry.predict(query), frozen.predict(query), cold.predict(query),
                     carry.predict(query, 'nearest'), prior[0], plan[-1], quantize(current)])


def replay(practice, q, ref, actions, limits):
    """Both forecast modes share only completed transitions. Never write estimates."""
    carry, cold = Memory(), Memory()
    carry.store = practice.store.copy()
    preds = {key: [] for key in MODES}
    offset = 0
    for t in STARTS:
        if t + H >= len(q):
            break
        plans = (held_target(ref[t], actions[t], limits),
                 references(ref[t], actions[t:t+H], limits))
        np.testing.assert_allclose(plans[1], ref[t:t+H+1], rtol=0., atol=1.e-10)
        for key, plan in zip(MODES, plans, strict=True):
            preds[key].append(predictions(q[t-1], q[t], plan, carry, practice, cold))
        # At the next reading t+H the starts offset+1 through t have matured.
        feedback = Stroke(0, False, False, False, t+H-offset,
                          q[offset:t+H+1], ref[offset:t+H+1])
        carry.observe(feedback)
        cold.observe(feedback)
        offset = t
    return preds, carry, offset


def errors(arm, actual, pred):
    joint = np.abs(pred - actual[:, None]).mean(axis=2) * 1000
    center = arm.pose(pred.reshape(-1, 5))[:, :3].reshape(*pred.shape[:2], 3)
    mm = np.linalg.norm(center - arm.pose(actual)[:, None, :3], axis=2) * 1000
    return dict(mrad=joint.tolist(), mm=mm.tolist())


def revisit(arm, memory, probes, queries):
    actual = np.stack([s.q[s.end] for s in probes])
    pred = np.stack([memory.predict(query) for query in queries])
    return {k: float(np.mean(v)) for k, v in errors(arm, actual, pred[:, None]).items()}


def overlap(memory, queries, table_count):
    """Descriptive check. Did any drop observation enter a table local fit?"""
    bank, _ = memory.matrix()
    hits = 0
    for x, _, _ in queries:
        distance = np.square(bank - x[:, None]).sum(2)
        nearest = np.argpartition(distance, 47, axis=1)[:, :48]
        hits += int((nearest >= table_count).any(axis=1).sum())
    return hits


def summarize(rows, mode, before):
    # Rows are releases, never treat the 20 windows as independent starts.
    windows = dict(first=slice(1), first5=slice(5), later=slice(5, None), all=slice(None))
    stats = {}
    for label, selection in windows.items():
        scores = {}
        for unit in ('mrad', 'mm'):
            by_drop = np.array([np.mean(r[mode][unit][selection], axis=0) for r in rows])
            scores[unit] = dict(zip(ROLES, by_drop.mean(0).tolist(), strict=True))
            if unit == 'mrad':
                gain = by_drop - by_drop[:, :1]
                worst = (gain.sum(0) - gain.max(0)) / (len(rows)-1)
                scores['worst_gain_mrad'] = dict(zip(ROLES, worst.tolist(), strict=True))
        stats[label] = scores

    def beats(window, ratios):
        base = stats[window]['mrad']
        return all(base['carry'] < factor * base[k] and stats[window]['worst_gain_mrad'][k] > 0
                   for k, factor in ratios.items())

    complete = not any(r['missing'] for r in rows)
    retained = all(r['after']['mrad'] < 1.1 * before['mrad'] for r in rows)
    transfer = beats('first', dict(cold=.9, constant=.9, reference=.9, stationary=.9, nearest=1.))
    online = beats('first5', dict(cold=.9, frozen=.9, nearest=1., constant=1.,
                                  reference=1., stationary=1.))
    return dict(**stats, transfer=complete and transfer, online=complete and online and retained)


def report():
    from scripts.experimental import tt1065_rotary_transfer as optics
    from . import motion_memory_score as source
    from .motion_memory_score import _read, digest, payload

    start = process_time()
    plan = DROPS/'protocol.json'
    table_meta = model.ROOT/'results.json'
    drop_meta = DROPS/'results.json'
    files = {Path(__file__), ROOT/'PROTOCOL.md', plan, table_meta, drop_meta}
    pinned = {**_read(table_meta)['pins'], **_read(drop_meta)['pins']}

    def check(path):
        path = Path(path).resolve().relative_to(Path.cwd())
        assert pinned[str(path)] == digest(path)
        files.add(path)

    cases = payload.base.ROOT/'cases.json'
    for f in (source.__file__, model.__file__, optics.__file__, optics.MODEL, payload.__file__,
              source.authority.DATA, cases, payload.ROOT/'original.json', plan):
        check(f)
    data, _ = payload.load('original')
    files.add(payload.ROOT/'original.npz')
    ids = [r['launch'] for r in _read(cases)['rows']]
    with np.load(source.authority.DATA) as bank:
        limits = bank['limits'][0]
    training = source.archived({k: v[61:] for k, v in data.items()}, ids[61:], limits)
    probes = source.archived(data, ids[:61], limits)
    assert len(training) == 142 and len(probes) == 60
    assert set(ids[:61]).isdisjoint(ids[61:])
    practice = Memory()
    for stroke in training:
        practice.observe(stroke)
    arm = optics.Arm()
    queries = [s.query() for s in probes]
    before = revisit(arm, practice, probes, queries)
    table_count = practice.matrix()[0].shape[1]
    panels = {}
    for panel in ('shift', 'native'):
        rows = []
        for i, (seed, shift) in enumerate(_read(plan)['jobs']):
            file = DROPS/f'{panel}-{i}-ramp.json.gz'
            check(file)
            record = _read(file)
            trial = record['trial']
            assert trial['view'] == 'wrist' and trial['seed'] == seed and record['role'] == 'ramp'
            expected = shift if panel == 'shift' else {}
            assert all(v == expected.get(k, 0 if k == 'delay_steps' else 1.)
                       for k, v in trial['physics'].items())
            q, ref = (np.array([h[j][:5] for h in record['history']]) for j in (0, 1))
            pred, updated, writes = replay(practice, q, ref, np.array(trial['actions']),
                                           np.array(record['limits']))
            actual = q[2*H:STARTS[-1]+H+1:H]
            rows.append(dict(seed=seed, missing=len(STARTS)-len(actual), writes=writes,
                             first_hit_tick=record['proof']['impacts'][0]['start']*60,
                             after=revisit(arm, updated, probes, queries),
                             mixed_table_fits=overlap(updated, queries, table_count),
                             **{k: errors(arm, actual, np.stack(v)) for k, v in pred.items()}))
        panels[panel] = dict(rows=rows, **{k: summarize(rows, k, before) for k in MODES})
    return dict(panels=panels, roles=list(ROLES), starts=list(STARTS), before=before,
                training=len(training), transitions=table_count,
                probes=len(probes), missing_probes=61-len(probes),
                gates={k: {g: all(p[k][g] for p in panels.values()) for g in ('transfer', 'online')}
                       for k in MODES}, pins={str(f.resolve().relative_to(Path.cwd())): digest(f)
                                            for f in sorted(files)}, cpu=process_time()-start)


if __name__ == '__main__':
    from .motion_memory_score import _write
    result = report()
    _write(ROOT/'results.json', result)
    print(result['gates'], result['cpu'])
