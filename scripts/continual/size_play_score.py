"""CL1594. Trace a change from detector size to execution and subsequent flight."""
import argparse
import json
from math import isclose
from pathlib import Path
from statistics import median

from . import size_play as run

ROOT = run.ROOT


def verified(root, panel, g, pins):
    path = run.altered(root, panel, g)
    data = run.read(path)
    pins[str(path)] = run.archive.digest(path)
    for k, v in data['pins'].items():
        if k not in pins:
            pins[k] = run.archive.digest(k)
        assert pins[k] == v, k
    rows = run.restored(run.read(run.baseline(panel, g)), data['diff'])
    assert run.sha256(run.packed(rows)).hexdigest() == data['sha256']
    return rows


def arm_check(rows, panel, g):
    from . import desk_span, stopping_play_score, settle_credit_score
    if panel == 'mixed':
        fit = json.loads(settle_credit_score.run.MODEL.read_bytes())
        return settle_credit_score.verify(rows, g, 'base', fit)
    clock = 'uniform' if panel == 'even' else 'locked'
    with desk_span.config('instant'):
        return stopping_play_score.verify(rows, g, clock, 'instant')


def verify_marks(base, new, trace, cutoff):
    """Verify the unmodified centers on the shared trajectory, plus the new radius."""
    measured, changed, gate, raw, adjusted, crossed = 0, 0, 0, 0, 0, 0
    counts = [0, 0]
    held = []
    for a, b, z in zip(base['detections'], new['detections'], trace['frames']):
        if a['gate']['read'] > cutoff+1.e-7:
            break
        measured += 1
        assert a['gate']['read'] == b['gate']['read']
        assert a['gate']['stamp'] == b['gate']['stamp'] == z[0]
        assert a['wrist'] == b['wrist'] and a['face'] == b['face']
        x, y = a['ball'], b['ball']
        assert bool(x) == bool(y) == (z[1] is not None)
        gate += a['gate'] != b['gate']
        if len(held) < 5:
            if x and a['face']:
                held.append(x[2])
            else:
                held.clear()
        if x:
            assert x[:2] == y[:2] and isclose(y[2], z[1], abs_tol=1.e-10, rel_tol=0.)
            changed += abs(x[2]-y[2]) > 1.e-8
            if len(held) == 5:
                applied, unmodified = (v[2]/median(held) for v in (x, y))
                raw += not .5 < unmodified < 1.85
                adjusted += not .5 < applied < 1.85
                crossed += (applied > 1.45) != (unmodified > 1.45)
                counts[0] += applied > 1.45
                counts[1] += unmodified > 1.45
    if cutoff == float('inf'):
        assert measured == len(base['detections']) == len(new['detections']) == len(trace['frames'])
    return dict(measured=measured, changed=changed, gate=gate, raw=raw, adjusted=adjusted,
                crossed=crossed, large=counts[0], raw_large=counts[1])


def effect(a, b, direct):
    assert a['seed'] == b['seed'] and a['level'] == b['level']
    labels = ('obs', 'issued', 'measured', 'encoder', 'effect', 'choice', 'opening',
              'started', 'stopped')
    changed = dict.fromkeys(labels+('packets', 'horizon'), 0)
    first = {}
    for t, u in zip(a['trace'], b['trace'], strict=True):
        assert t['i'] == u['i'] and t['obs']['now'] == u['obs']['now']
        diff = {k: t[k] != u[k] for k in labels}
        diff['packets'] = t['obs']['samples'] != u['obs']['samples']
        x, y = [p['choice'] for p in (t, u)]
        diff['horizon'] = bool(x) != bool(y) or bool(x and abs(x['h']-y['h']) > 1.e-7)
        for k, different in diff.items():
            if different:
                changed[k] += 1
                first.setdefault(k, t['obs']['now'])
    return dict(shared_start=direct, changes=changed, first=first, reads=len(a['trace']),
                contacts=a['contacts'] != b['contacts'], reference=a['prefix'] != b['prefix'],
                prior=a['optical_prior'] != b['optical_prior'], feedback=a['lesson'] != b['lesson'],
                material=a['material_lesson'] != b['material_lesson'])


def observe(r):
    ordered = r['detections']
    grant = next((d['gate']['read'] for d in ordered if d['gate']['verified']), None)
    active = next((t['obs']['now'] for t in r['trace'] if t['started']), None)
    end = next((t['obs']['now'] for t in r['trace'] if t['stopped']), None)
    return dict(grant=grant, start=active, stop=end, packets=sum(
        v is not None for t in r['trace'] for v in t['obs']['samples']))


def compare(a, b, action, g, **extra):
    from . import flight_band_score as grade
    common = grade.audit.interval(a) & grade.audit.interval(b)
    row = dict(seed=a['seed'], level=a['level'], offer=a['offer'], g=g, causal=action, **extra)
    for mode, trial in (('zero', a), ('other', b)):
        row[mode] = dict(grade.summarize(trial, common), **observe(trial))
    return row


def summary(rows):
    from . import flight_band_score as grade
    out = grade.aggregate(rows, ('zero', 'other'))
    for k in ('zero', 'other'):
        out[k]['packets'] = sum(r[k]['packets'] for r in rows)
        out[k]['held_grants'] = sum(r['level'] is None and r[k]['grant'] is not None for r in rows)
        out[k]['grants'] = sum(r['level'] is not None and r[k]['grant'] is not None for r in rows)
        out[k]['first_two'] = out[k]['offers'][:2]
    out['diff'] = {k: sum(r['causal']['changes'][k] for r in rows)
                   for k in rows[0]['causal']['changes']}
    out['episodes'] = {k: sum(r['causal'][k] for r in rows)
                       for k in ('contacts', 'reference', 'prior', 'feedback', 'material')}
    out['decisions'] = {k: sum(r['zero'][k] != r['other'][k] for r in rows)
                        for k in ('grant', 'start', 'stop')}
    out['commands'] = [r['seed'] for r in rows if r['causal']['changes']['issued']]
    out['direct'] = [r['seed'] for r in rows if r['causal']['shared_start']
                     and r['causal']['changes']['issued']]
    out['reads'] = sum(r['causal']['reads'] for r in rows)
    return out


def files():
    from . import flight_band_score as grade, settle_credit_score
    return [Path(module.__file__) for module in (grade, grade.old, grade.bound, grade.audit, grade.score,
            grade.audit.motion, settle_credit_score, run, run.archive, run.archive.size)]


def report():
    sources = files()+[Path(__file__), ROOT/'PROTOCOL.md', run.archive.ROOT/'results.json.gz']
    pins = {str(p.resolve().relative_to(Path.cwd())): run.archive.digest(p) for p in sources}
    saved = run.read(run.archive.ROOT/'results.json.gz')
    results, stats, checks = {}, {}, {}
    for panel in run.PANELS:
        records, proof = [], []
        for g in range(4):
            baseline = run.read(run.baseline(panel, g))
            modified = verified(ROOT, panel, g, pins)
            source = run.original(panel, g)
            assert saved['pins'][str(source)] == pins[str(source)]
            witness = run.read(source)['rows']
            proof.append(arm_check(modified, panel, g))
            same = True
            for a, b, z in zip(baseline, modified, witness, strict=True):
                assert a['seed'] == z['seed']
                prefix = same and a['prefix'] == b['prefix']
                action = effect(a, b, prefix)
                stop = action['first'].get('issued', float('inf'))
                marked = verify_marks(a, b, z, stop) if prefix else {}
                records.append(compare(a, b, action, g, frame=marked))
                same = prefix and 'issued' not in action['first']
        checks[panel] = proof
        results[panel] = records
        out = stats[panel] = summary(records)
        out['frame'] = {k: sum(r['frame'].get(k, 0) for r in records)
                        for k in records[0]['frame']}
    return dict(pins=pins, checks=checks, stats=stats, rows=results)


def finish(folder, result, record):
    path = folder/'results.json.gz'
    if record:
        with path.open('xb') as f:
            f.write(run.gzip.compress(run.packed(result), mtime=0))
    else:
        assert run.packed(result) == run.packed(run.read(path))
    print('CPU', run.archive.cpu())
    for panel, s in result['stats'].items():
        print(panel, s['commands'], s['diff'], s['episodes'], s['decisions'], s.get('frame'))
        for k in ('zero','other'):
            x = s[k]
            print(k, x['hits'], x['first_two'], x['gained'], x['displaced'], x['movement']['measured'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--record', action='store_true')
    args = parser.parse_args()
    finish(ROOT, report(), args.record)


if __name__ == '__main__':
    main()
