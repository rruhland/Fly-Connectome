"""CL1674. Test chronological response evidence on two development film panels."""
import gzip
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path

import numpy as np

from . import paired_opening_credit as actor, paired_opening_room as room, transfer_filter as shift
from .paired_opening_room import ROOT, TICKS, screen, study, run, motor, law, fork, train, src, ref

MODES = ('update', 'erased', 'reverse', 'recent', 'opening', 'continuation', 'reset', 'fixed')
ARMS = ('original', 'exchange', 'switch_back', 'desk', 'delay', 'rotate')
ZERO = ('erased', 'reset', 'fixed')


def practice(play, sim, files):
    """Recover paired practice models and verify which returns go with which trace."""
    fit = screen.model(files)
    record = json.loads(gzip.decompress((study.ROOT/'fit.json.gz').read_bytes()))
    models = []
    for h in train.histories(files, False):
        bank = run.start(2)
        for e in h:
            j = len(models)
            assert record['seeds'][j] == e['r']['seed']
            body = bank[:, :24].reshape(2, 3, 8)[:, :, :3].sum(-1).mean(0)
            t, r = study.cues(e, body)
            np.testing.assert_allclose(t, fit['start'][j], atol=1.e-9, rtol=0)
            np.testing.assert_allclose(r, fit['revision'][j], atol=1.e-9, rtol=0)
            for i, p in enumerate(e['p']):
                u, _ = play(p, e, e['x'][None], bank[i:i+1])
                y = sim(p, u, e['setup'])
                assert run.fit.prev.count(y, e['deadline'])[0] == record['hits'][j][i][0][0]
            models.append(bank[:, :24].reshape(2, 3, 8).copy())
    fit['first_delta'], fit['later_delta'] = actor.contrasts(fit, record['hits'], record['seeds'])
    return fit, np.array(models)


def error(du, q, evidence):
    """Use prior observations only for weighting. Report the next observed error."""
    pred, y = actor.motion(du, q, evidence.models)
    mean = pred.mean(1).mean(0)
    d = (pred[:, 0]-pred[:, 1])*.5
    adjustment = np.mean(evidence.weights()[:, None, None]*d, axis=0)
    return np.stack([abs(mean + x*adjustment - y) for x in (1, 0, -1)])


def desk(models):
    logs = run.brake.response.logs
    raw = logs.recorded()
    observations = list(logs.read(StringIO(raw)))
    assert [int(k) for k, _ in observations] == list(range(41, 59))
    evidence = actor.Evidence(models)
    rows = []
    for key, trace in observations:
        t, u, q = map(np.array, zip(*trace))
        du = np.diff(u[:-1], axis=0, prepend=np.zeros((1, 3)))/run.STEP
        q = q/run.STEP
        err = error(du, q, evidence)
        rows.append(dict(key=key, dt=np.diff(t[:10]), errors=err,
                         confidence=np.mean(abs(evidence.weights()))))
        evidence.observe(du, q)
    return dict(digest=sha256(raw.encode()).hexdigest(), source=logs.SOURCE, rows=rows,
                axes=np.concatenate([r['errors'] for r in rows[10:]], axis=1).mean(1))


def condition(e, name, model):
    p = e['p'][0]
    if name == 'switch_back':
        name = 'exchange' if e['r']['offer'] in (2, 3) else 'original'
    if name == 'exchange':
        return train.alt.exchange(p)
    return p if name == 'original' else shift.response(p, model, name)


def decide(fit, m, e, evidence, role):
    body = m[:24].reshape(3, 8)[:, :3].sum(1)
    t, r = study.cues(e, body)
    if t is None:
        return 0, 0
    w = evidence.weights()
    if role in ZERO:
        w *= 0.
    elif role == 'reverse':
        w *= -1.
    a = actor.opening(fit, t, w*(role != 'continuation'))
    b = 0 if r is None else actor.continuation(fit, a, r, w*(role != 'opening'))
    if role in ZERO:
        assert (a, b) == screen.choose(fit, t, r, 'flex')
    return a, b


def observe(e, u, reads, evidence):
    """Rounded encoder readings arrive before each write. No final label padding."""
    start, end = e['r']['start'], e['stop']
    du = np.diff(u[start-1:end-1, 1:4], axis=0)
    q = reads[start:end, 6:9]/run.STEP
    np.testing.assert_array_equal(q, np.floor(reads[start:end, :3]/run.STEP+.5))
    err = error(du, q, evidence).mean(1)
    evidence.observe(du, q)
    return err


def play_history(play, sim, fit, models, history, name, desk_shape):
    prior = run.start(len(MODES))
    bank = prior.copy()
    records = [actor.Evidence(models, recent=role == 'recent') for role in MODES]
    rows = []
    for e in history:
        r, start, stop = e['r'], e['r']['start'], e['stop']
        assert r['offer'] == len(rows)
        p = condition(e, name, desk_shape)
        bank[-2:] = prior[-2:]
        choices = [decide(fit, m, e, ev, role)
                   for m, ev, role in zip(bank, records, MODES, strict=True)]
        a, b = np.array(choices).T
        x = study.rates(e, fit['early'][a], fit['late'][b])
        u, q = play(p, e, x, bank, detail=True)
        bank[-1:] = prior[-1:]
        u[-1:], q[-1:] = play(p, e, x[-1:], bank[-1:], learning='fixed', detail=True)
        motor.check_commands(e, u)
        if not r['offer']:
            assert np.all(u[:-1] == u[0])
        results = []
        for t in TICKS:
            y = sim(room.drop_timing.desynchronize(p, t), u, e['setup'])
            results.append(run.fit.prev.count(y, e['deadline']))
            if t == 0:
                central = y
        scores = np.array(results)
        low, high = [run.fit.prev.count(central, e['deadline'], mm) for mm in (40, 50)]
        if name == 'original' and e['panel'] == 'gentle':
            np.testing.assert_array_equal(u[1], e['tape'])
        if start is None:
            assert not scores.any()
        detail, cache = {}, {}
        for j, (role, ev) in enumerate(zip(MODES, records, strict=True)):
            changed = np.flatnonzero((u[j] != u[0]).any(axis=1))
            if len(changed):
                d = changed[0]
                assert start <= d < stop
                np.testing.assert_array_equal(q[j, :d+1, :3], q[0, :d+1, :3])
            else:
                np.testing.assert_array_equal(scores[:, j], scores[:, 0])
            values = dict(choice=choices[j], first_difference=int(d-start) if len(changed) else None,
                          timed=scores[:, j], hits=scores[1, j], low=low[j], high=high[j],
                          contacts=central[j, central[j, :, 3] > 0, :4])
            if start is not None:
                key = u[j].tobytes()
                if key not in cache:
                    np.testing.assert_allclose(q[j, :, :3],
                        run.audit.archive.measured(p, u[j])[:-1, 1:4], atol=1.e-9, rtol=0)
                    cache[key] = run.audit.motion(p, u[j], start, stop)
                values.update(pitch=u[j, start:stop, 1:4].astype(int), motion=cache[key])
                if role not in ZERO:
                    values['confidence'] = np.mean(abs(ev.weights()))
                    values['errors'] = observe(e, u[j], q[j], ev)
            detail[role] = values
        rows.append(dict(panel=e['panel'], group=r['group'], seed=r['seed'], offer=r['offer'],
                         arm=name, start=start, stop=stop, deadline=e['deadline'], level=p[109],
                         table=detail))
    return rows


def stats(rows):
    result = {}
    group, offer, level = (np.array([r[key] for r in rows]) for key in ('group', 'offer', 'level'))
    n = np.array([r['table']['update']['hits'] for r in rows])
    for mode in MODES:
        values = [r['table'][mode] for r in rows]
        changed = [v['first_difference'] for v in values if v['first_difference'] is not None]
        hits = np.array([v['hits'] for v in values])
        timed = np.array([v['timed'] for v in values])
        delta = n-hits
        motion = [v['motion'] for v in values if 'motion' in v]
        trends = {}
        for side in ('issued', 'measured'):
            traces = [m[side] for m in motion]
            trends[side] = dict(rapid=sum(t['rapid'] for t in traces),
                                turns=sum(t['reversals'] for t in traces),
                                speed=np.median([t['speed'] for t in traces]),
                                jerk=np.median([t['jerk_per_speed'] for t in traces]))
        result[mode] = dict(hits=hits.sum(), median=np.median(hits), active=len(motion),
            reached=[(hits >= k).sum() for k in (1, 2, 3, 4, 8)],
            by_offer=[hits[offer == j].sum() for j in range(6)],
            by_group=[hits[group == j].sum() for j in range(4)],
            by_level=[hits[level == v].sum() for v in (.62, .78)],
            low=sum(v['low'] for v in values), high=sum(v['high'] for v in values),
            timed=timed.sum(0), floor=timed.min(1).sum(),
            won=delta.clip(min=0).sum(), displaced=(-delta).clip(min=0).sum(),
            omit=[delta[group != j].sum() for j in range(4)],
            different=len(changed), initial=changed.count(0), motion=trends,
            tail=max(m['hold_deg'] for m in motion))
    return result


def check(rows, files):
    checks = {}
    for root in (study.ROOT, room.gentle_film.timing.play.ROOT):
        for g in range(4):
            path = root/f'check-{g}.json'
            files.append(path)
            checks.update({r['seed']: r['flex']['hits'] for r in json.loads(path.read_bytes())['rows']
                           if r['offer'] != 8})
    assert len(checks) == 48
    original = {r['seed']: r['table']['erased']['hits'] for r in rows if r['arm'] == 'original'}
    assert checks == original


def main():
    files = [*room.inputs(), Path(__file__), Path(actor.__file__), Path(shift.__file__),
             Path(run.brake.response.logs.__file__), shift.shape.ROOT/'results.json']
    shape = json.loads(files[-1].read_bytes())
    desk_shape = np.array(shape['fits']['shape'])
    rows = []
    with run.runtime() as play, law.runtime(fork) as sim:
        fit, models = practice(play, sim, files)
        public = desk(models)
        assert public['digest'] == shape['digest']
        print('desk', public['axes'], ref.job.cpu(), flush=True)
        for history in room.histories(files):
            for arm in ARMS:
                rows.extend(play_history(play, sim, fit, models, history, arm, desk_shape))
            print(len(rows), ref.job.cpu(), flush=True)
    assert len(rows) == 48*len(ARMS)
    check(rows, files)
    summary = {}
    for panel in ('switch', 'gentle'):
        for arm in ARMS:
            selected = [r for r in rows if r['panel'] == panel and r['arm'] == arm]
            summary[f'{panel}-{arm}'] = counts = stats(selected)
            print(panel, arm, [s['hits'] for s in counts.values()])
    room.save(ROOT/'results.json.gz', dict(rows=rows, stats=summary, desk=public, ticks=TICKS,
              models=models, pins=src.pins(files), cpu=ref.job.cpu()))


if __name__ == '__main__':
    main()
