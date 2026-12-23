"""CL709. Independently reconstruct updates and award active movement on native logs."""
import json
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch
import numpy as np
from . import native_labels as job

ROOT = job.ROOT


def confidence(joint):
    """Add prior-predicted labels to the six-dimensional projected regression."""
    from .shared_moments import projection
    p = np.stack([projection(i+1) for i in range(len(joint.gram))])
    gram = p @ joint.gram @ p.transpose(0, 2, 1)
    rhs = p @ joint.rhs[..., None]
    start = np.linalg.solve(gram, rhs)
    observe = joint.observe
    audit = dict(max_gap=0., horizons=0)

    def check(q, ref, learn):
        assert not learn
        observe(q, ref, learn)
        n = len(joint.recent)
        if not n:
            return
        prev = np.stack(joint.recent[::-1])
        goal = (q[:5]-prev[:, 0])/(np.arange(1, n+1)[:, None]*joint.stride)
        velocity = np.broadcast_to(joint.state[2], (n, 5))
        x = np.concatenate((goal[:, None], velocity[:, None], prev[:, 1:5]), axis=1)
        labels = x.transpose(0, 2, 1) @ start[:n]
        gram[:n] += x @ x.transpose(0, 2, 1)
        rhs[:n] += x @ labels
        current = np.linalg.solve(gram[:n], rhs[:n])
        gap = float(np.abs(current-start[:n]).max())
        assert gap < 1.e-9
        audit['max_gap'] = max(audit['max_gap'], gap)
        audit['horizons'] += n

    joint.observe = check
    return audit


def timing(left, right):
    from .wrist_exchange import sensor
    a, b = (d['record'] for d in (left, right))
    x, y = a['history'], b['history']
    raw = next((i for i, (s, t) in enumerate(zip(x, y)) if s[1] != t[1]), None)
    delivered = next((i for i in range(2, min(len(x), len(y)), 2)
                      if not np.array_equal(sensor.encoder(np.asarray(x[i-1][1])),
                                            sensor.encoder(np.asarray(y[i-1][1])))), None)
    write = next((i for i, (s, t) in enumerate(zip(a['tape']['actions'], b['tape']['actions']))
                  if s != t), None)
    assert raw is None or (write is not None and write < raw)
    assert delivered is None or raw < delivered
    return dict(action=write, raw=raw, sampled_delivery=delivered)


def contacts(record):
    moves = [e for e in record['tape']['events'] if e['kind'] == 'contact']
    rises = {e['index']: e['rise'] for e in record['tape']['events'] if e['kind'] == 'bounce'}
    paid = record['stats']['credited']
    rows = []
    for e, proof in zip(moves, record['proof']['impacts'], strict=True):
        assert e['time'] == proof['start']
        delta = np.subtract(e['impact'], e['center'])
        normal = np.asarray(e['normal'])
        mm = 1000*np.linalg.norm(delta-normal*(normal @ delta))
        i = e['index']
        assert i == len(rows)+1
        rows.append(dict(up=proof['face_vz'], normal=proof['face_normal'], rise=rises.get(i),
                         radius_mm=float(mm), active=i <= paid and proof['face_vz'] > .05))
    opening = next((i for i, row in enumerate(rows) if not row['active']), len(rows))
    return dict(contacts=rows, active_prefix=opening)


def replay(folder, bank, i, role, files):
    from .second_encounter import audit, proof
    from . import achieved_drop as base
    check = {}
    def build(*args):
        step = job.build(*args)
        if role == 'frozen':
            check.update(result=confidence(step.__self__.player.model))
        return step
    with (patch.object(audit, 'ROOT', folder), patch.object(audit.job, 'build', build),
          patch.object(audit.check, 'inspect', proof.inspect)):
        if role == 'aligned':
            path = folder/f'{role}-{i}.json.gz'
            files.add(path)
            d, score = audit.check.audit.load(path)
            with np.load(audit.source.split.DATA) as data:
                factor, _ = base.response.learn(data)
            def hold(k, make, *_):
                return job.build(bank, d['survey'], k, make, base, factor)
            v = audit.grader.diagnostic(d, score, role, hold)
            assert v['motion'] is None
        else:
            _, v, d = audit.replay(i, role, bank, files)
    if check:
        v.update(confidence=check['result'])
    assert d['role'] == role
    return v, d


def historical(panel, bank, files):
    from . import encounter_repeat as repeat, second_encounter as trial
    folder = (repeat if panel == 'cl694' else trial).ROOT
    path = folder/'results.json'
    files.add(path)
    expected = trial.worker._read(path)
    assert all(trial.digest(k) == h for k, h in expected['pins'].items())
    rows = []
    for i, row in enumerate(expected['rows']):
        results = {}
        for role in ('reset', 'frozen', 'cold'):
            v, d = replay(folder, bank, i, role, files)
            assert v['flights'] == row[role]['flights'] and v['writes'] == row[role]['writes']
            results[role] = dict(flights=v['flights'], ticks=v['ticks'])
            if role == 'reset':
                initial = d
            if role == 'frozen':
                results.update(versus_frozen=timing(initial, d), confidence=v['confidence'])
        rows.append(results)
    return rows


def summarize(rows):
    from .held_transfer_score import compare
    scores = {k: [row[k]['flights'] for row in rows] for k in job.ROLES}
    active = {k: [row[k]['active_prefix'] for row in rows] for k in job.ROLES}
    pairs = {}
    for a, b in [('reset', k) for k in job.ROLES[1:]] + [('issued', 'reset')]:
        test = compare(scores, a, b)
        test.update(wins=sum(d > 0 for d in test['delta']), losses=sum(d < 0 for d in test['delta']),
                    saved=sum(x >= 3 > y for x, y in zip(active[a], active[b])),
                    displaced=sum(y >= 3 > x for x, y in zip(active[a], active[b])),
                    censored=any(row[k]['censored'] for row in rows for k in (a, b)))
        test['promote'] = test['passed'] and not test['censored'] and not test['displaced']
        pairs[a+'_'+b] = test
    return dict(rows=rows, scores=scores, active=active, tests=pairs,
                correct=all(pairs['reset_'+b]['promote'] for b in ('frozen', 'rotated', 'zero')),
                issued=pairs['issued_reset']['promote'])


def report(panel, history_only=False):
    from .second_encounter import audit, proof, worker, digest
    begin = process_time()
    files = {Path(__file__), Path(job.__file__), Path(proof.__file__), Path(proof.proof.__file__),
             Path(audit.clock.__file__), Path(audit.margin.__file__)}
    bank = job.donor(panel, files)
    history = historical(panel, bank, files)
    print('history', panel, [r['versus_frozen'] for r in history], flush=True)
    if history_only:
        return
    folder = ROOT/panel
    condition = job.setup(panel)[1]
    cpu = 0.
    rows = []
    for i in range(4):
        row = {}
        tag, angle, settings = condition(i)
        for role in job.ROLES:
            v, d = replay(folder, bank, i, role, files)
            assert d['profile_sha256'] == digest(job.optics.PROFILE)
            assert (d['rig'], d['twist']) == (tag, angle)
            assert [d['release'], d['condition']] == json.loads(json.dumps(settings))
            if role == 'reset':
                ref = d
            assert all(ref[f] == d[f] for f in ('survey', 'case', 'release_index'))
            audit.check.audit.inputs(ref, d)
            r = d['record']
            v.update(**contacts(r), vs_reset=timing(ref, d), missing=r['views'].count('missing'),
                     mono=r['views'].count('outside'), pairs=r['views'].count('both'))
            row[role] = v
            cpu += d['cpu']
        rows.append(row)
        print(panel, i, {k: (v['flights'], v['active_prefix']) for k, v in row.items()}, flush=True)
    results = summarize(rows)
    worker._write(folder/'results.json', dict(**results, archive=history, cpu=cpu+process_time()-begin,
        pins={str(p.resolve().relative_to(Path.cwd())): digest(p) for p in files}))


if __name__ == '__main__':
    sys.setrecursionlimit(6000)
    report(sys.argv[1], '--archive' in sys.argv)
