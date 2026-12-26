"""CL1636. Reissue pitch commands on novel and unannounced arm responses."""
from copy import deepcopy
import json
from pathlib import Path

import numpy as np

from . import joint_phase_practice as study
from .joint_phase_practice import ROOT, cpu, table, run, phase, train, job, src, law, fork


SHAPES = {
    'A': (.12, .34, .44, .50, .70, .94, 1.06, .98, 1.),
    'B': (.40, .87, 1.10, .97, .86, .90, .95, .97, 1.),
    'C': (0., .02, .08, .22, .40, .58, .80, .95, 1.)
}
NOVEL = ('ABC', 'BCA', 'CAB', 'CBA', 'BAC', 'ACB', 'BBB', 'CCC')
OLD = ('desk', 'delay')
OTHER = {a: b for group in (NOVEL[:3], NOVEL[3:6], NOVEL[6:], OLD)
         for a, b in zip(group, group[1:] + group[:1], strict=True)}
MODES = ('carry', 'frozen', 'empty', 'wrong', 'recent', 'table_recent', 'vision',
         'base', 'positive', 'negative')
BASE = MODES.index('base')
TRACKED = ('carry', 'frozen', 'empty', 'wrong', 'recent', 'table_recent')


def condition(e, name, desk):
    """Evaluator only. The policy receives neither a shape nor a switch label."""
    p = e['p'][0].copy()
    if name in OLD:
        return job.trial.response(p, desk, name)
    a = p[31:58].reshape(3, 9)
    a[:] = np.stack([SHAPES[k] for k in name]) * a[:, -1, None]
    return p


def probes(memory, rows):
    w = memory.coefficients()
    out = []
    for name, du, enc in rows:
        x, y = phase.increments(du, enc)
        errors = np.abs(np.einsum('tij,ij->ti', x, w) - y)[:table.N]
        out.append(dict(name=name, early=errors[:5].mean(), all=errors.mean()))
    return out


def choose(models, visual, memory, mode):
    if mode == 'base':
        return 0
    model = models[mode if mode in ('positive', 'negative') else 'all']
    z = None if mode == 'vision' else memory.evidence()
    return int(np.argmax(phase.values(model, visual, z)))


def score_options(play, sim, e, p, x, inner):
    """Grader-only interventions from the unmodified player's prefix."""
    states = np.repeat(inner[None], len(x), axis=0)
    u, _ = play(p, e, x, states)
    job.check_commands(e, u)
    y = sim(p, u, e['setup'])
    return u, run.fit.prev.count(y, e['deadline'])


def episode(history, name, surprise, desk, games, checks, models, play, sim):
    g = history[0]['r']['group']
    first = condition(history[0], name, desk)
    other = condition(history[0], OTHER[name], desk)
    fitting = study.table_receipts(first, games[2 * g])
    challenge = study.table_receipts(first, games[2 * g + 1])
    same = study.apply_table(fitting)
    wrong = study.apply_table(study.table_receipts(other, games[2 * g]))
    memory = {m: deepcopy(same) for m in MODES}
    memory['wrong'] = wrong
    for m in ('empty', 'recent', 'vision', 'base'):
        memory[m] = phase.Response()

    def retention():
        return {k: {m: probes(memory[m], panel) for m in TRACKED}
                for k, panel in [('repeat', fitting), ('new', challenge)]}

    before = retention()
    inner = run.start(len(MODES))
    rows = []
    for e in history:
        r = e['r']
        lo, hi = r['start'], e['stop']
        assert r['offer'] == len(rows)
        p = condition(e, OTHER[name] if surprise and len(rows) >= 3 else name, desk)
        np.testing.assert_array_equal(p[31:107], (other if surprise and len(rows) >= 3 else first)[31:107])
        visual = phase.optics(e['frames'][0]) if lo is not None else None
        choices = [0 if lo is None else choose(models, visual, memory[m], m) for m in MODES]
        x = e['phase_inputs']
        base_start = inner[BASE].copy()
        u, q = play(p, e, x[choices], inner)
        job.check_commands(e, u)
        y = sim(p, u, e['setup'])
        hits = run.fit.prev.count(y, e['deadline'])
        if name in OLD:
            old_tape, old_hits = checks[name, e['panel'], r['seed']]
            np.testing.assert_array_equal(u[BASE, :, 1:4], old_tape)
            assert hits[BASE] == old_hits
        if not rows:
            for m in ('frozen', 'table_recent'):
                np.testing.assert_array_equal(u[0], u[MODES.index(m)])
            for m in ('recent', 'vision'):
                np.testing.assert_array_equal(u[2], u[MODES.index(m)])
        detail = {}
        cache = {}
        for j, m in enumerate(MODES):
            key = u[j].tobytes()
            if key not in cache:
                np.testing.assert_allclose(q[j], run.audit.archive.measured(p, u[j])[:-1, 1:4],
                                           atol=1.e-9, rtol=0)
                cache[key] = None if lo is None else run.audit.motion(p, u[j], lo, hi)
            if lo is not None and m not in ('vision', 'base', 'frozen'):
                if m in ('recent', 'table_recent'):
                    memory[m] = phase.Response()
                memory[m].learn(*study.receipts(u[j], q[j], lo))
            detail[m] = dict(choice=choices[j], hits=hits[j], motion=cache[key],
                             pitch=u[j, :, 1:4].astype(int), contacts=y[j, y[j, :, 3] > 0, :4])
            different = np.flatnonzero((u[j] != u[0]).any(axis=1))
            if len(different):
                d = different[0]
                assert lo <= d < hi
                np.testing.assert_array_equal(q[j, :d + 1], q[0, :d + 1])
                detail[m]['first_difference'] = int(d - lo)
            else:
                assert hits[j] == hits[0]
                detail[m]['first_difference'] = None
        # No counterfactual is exposed to any memory or decision.
        options, probe = score_options(play, sim, e, p, x, base_start)
        np.testing.assert_array_equal(options[0], u[BASE])
        assert probe[0] == hits[BASE]
        if not rows:
            np.testing.assert_array_equal(options[choices], u)
            np.testing.assert_array_equal(probe[choices], hits)
        rows.append(dict(seed=r['seed'], offer=r['offer'], start=lo, stop=hi,
                         deadline=e['deadline'], visual=visual, table=detail, probe=probe))
    after = retention()
    assert all(before[k]['frozen'] == after[k]['frozen'] for k in before)
    return dict(group=g, panel=e['panel'], name=name, surprise=surprise,
                before=before, after=after, events=rows)


def score(histories):
    items = [(s, e) for s in histories for e in s['events']]
    stats = {}
    group = np.array([s['group'] for s, _ in items])
    offer = np.array([e['offer'] for _, e in items])
    a = np.array([e['table']['carry']['hits'] for _, e in items])
    for m in MODES:
        options = [e['table'][m] for _, e in items]
        n = np.array([o['hits'] for o in options])
        d = a - n
        motion = [o['motion'] for o in options if o['motion'] is not None]
        movement = {}
        for side in ('issued', 'measured'):
            tracks = [o[side] for o in motion]
            movement[side] = dict(rapid=sum(x['rapid'] for x in tracks),
                                  reversals=sum(x['reversals'] for x in tracks),
                                  speed=float(np.median([x['speed'] for x in tracks])),
                                  jerk=float(np.median([x['jerk_per_speed'] for x in tracks])))
        changes = [o['first_difference'] for o in options if o['first_difference'] is not None]
        isolated = [e['probe'][x['choice']] for (_, e), x in zip(items, options, strict=True)]
        stats[m] = dict(hits=n.sum(), median=np.median(n), changed=len(changes),
                        at_start=changes.count(0), offered=len(items), active=len(motion),
                        by_offer=[n[offer == j].sum() for j in range(6)],
                        reached=[sum(n >= j) for j in (1, 2, 3, 4, 8)],
                        won=d.clip(min=0).sum(), displaced=(-d).clip(min=0).sum(),
                        won_pair=sum((a >= 2) & (n < 2)), lost_pair=sum((a < 2) & (n >= 2)),
                        omit=[d[group != g].sum() for g in range(4)],
                        actions=np.bincount([o['choice'] for o in options], minlength=len(phase.OFFSETS)),
                        isolated=sum(isolated), isolated_pairs=sum(np.array(isolated) >= 2),
                        motion=movement, peak=max(o['hold_deg'] for o in motion))
    probe = np.array([e['probe'] for _, e in items])
    return dict(table=stats, best_per_offer=probe.max(axis=1).sum(), best_single=probe.sum(axis=0).max())


def stages(histories):
    primary = [s for s in histories if s['name'] in NOVEL and not s['surprise']]
    switched = [s for s in histories if s['surprise']]
    yield 'primary', primary
    yield 'mixed', [s for s in primary if s['name'] in NOVEL[:6]]
    yield 'extremes', [s for s in primary if s['name'] in NOVEL[6:]]
    yield 'switch', [dict(s, events=s['events'][3:]) for s in switched]
    for name in NOVEL + OLD:
        yield name, [s for s in histories if s['name'] == name and not s['surprise']]


def main(dest=ROOT / 'results.json.gz', fit=ROOT / 'fit.json.gz'):
    if dest.exists():
        raise FileExistsError(dest)
    trained = study.read(fit)
    models = {k: {p: np.asarray(v) for p, v in raw.items()} for k, raw in trained['models'].items()}
    files = [Path(k) for k in trained['pins']]
    assert src.pins(files) == trained['pins']
    files.extend([fit, Path(__file__), table.TEST,
                  job.trial.shape.ROOT / 'results.json', job.trial.ROOT / 'results.json.gz'])
    desk = np.array(json.loads(files[-2].read_bytes())['fits']['shape'])
    checks = {}
    for h in study.read(files[-1])['rows']:
        if h['player'] == 'capped' and h['arm'] in OLD:
            for rec in h['events']:
                checks[h['arm'], h['panel'], rec['seed']] = rec['tape'][0], rec['scores'][0]
    assert len(checks) == 96
    games, missing = table.requests(table.TEST)
    w = np.array(json.loads(run.BASE.read_bytes())['models']['free']['w'])
    histories = []
    with run.runtime() as play, law.runtime(fork) as sim:
        for batch in train.histories(files, True):
            for e in batch:
                e['phase_inputs'] = study.phase_inputs(e, w)
            for name in NOVEL + OLD:
                original = episode(batch, name, False, desk, games, checks, models, play, sim)
                histories.append(original)
                if name in NOVEL:
                    switched = episode(batch, name, True, desk, games, checks, models, play, sim)
                    for a, b in zip(switched['events'][:3], original['events'][:3], strict=True):
                        for m in MODES:
                            np.testing.assert_array_equal(a['table'][m]['pitch'], b['table'][m]['pitch'])
                            assert a['table'][m]['hits'] == b['table'][m]['hits']
                    histories.append(switched)
            print("histories", len(histories), cpu(), flush=True)
    assert len(histories) == 144
    result = {key: score(panel) for key, panel in stages(histories)}
    study.write(dest, dict(pins=src.pins(files), missing=missing, stats=result, rows=histories,
                           cpu=cpu()))
    for key, s in result.items():
        print(key, [(v['hits'], v['reached'][1]) for v in s['table'].values()])
    print("screen saved", cpu())


if __name__ == '__main__':
    main()
