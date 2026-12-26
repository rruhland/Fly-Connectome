"""CL1635. Observe in delivery order, then grade with hidden labels and deadlines."""
import gzip
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from time import process_time

from . import fall_origin as observer, earlier_reference as age

ROOT = Path('artifacts/cl1635_fall_origin')

METHODS = ('baseline', *observer.METHODS)
GENUINE = ('drop', 'nudge', 'fast')


def trace(reads):
    witness = observer.Witness()
    return {row['read']:witness.read(row['read'], row['side'], row['wrist']) for row in reads}


def together(r):
    a, b = r['bilateral'], r['research']
    if a is None or b is None:
        return None
    lo, hi = sorted((a,b))
    if hi-lo > .080 or any(lo < t <= hi for t in r['locks']):
        return None
    return hi


def cue(r, later):
    t = r['bilateral']
    if later and t is not None:
        when = next((x for x in r['values'] if x > t), None)
        if when is None or any(t < z <= when for z in r['locks']):
            return None
        return when
    return t


def timings(r, comparison):
    """A veto only. No retrospective pairing with a different research episode."""
    when = cue(r, comparison == 'later')
    output = together(r) if comparison == 'coincident' else when
    values = r['values'].get(when,{})
    return dict(baseline=output, **{
        k:output if values.get(k) is not None and values[k] < observer.MIDPOINT_M else None
        for k in observer.METHODS})


def summary(rows, comparison):
    records = [timings(r, comparison) for r in rows]
    scores = {}
    for method in METHODS:
        times = [v[method] for v in records]
        grades = [age.timing.score.grade(r,t) for r,t in zip(rows,times,strict=True)]
        groups = {s:[[r['seed'], r['kind']] for r,g in zip(rows,grades,strict=True) if s == g]
                  for s in ('timely','late','false','silent')}
        leads = [1000*(r['deadline']-t) for r,t,g in zip(rows,times,grades,strict=True)
                 if g == 'timely']
        scores[method] = dict(counts={k:len(v) for k,v in groups.items()},
            timely=groups['timely'], false=groups['false'], late=groups['late'],
            missing=sum(a['baseline'] is not None and method != 'baseline' and
                        r['values'][cue(r, comparison == 'later')][method] is None
                        for r,a in zip(rows,records,strict=True)),
            median_lead_ms=median(leads) if leads else None,
            spare_read=sum(t >= 1000/30 for t in leads), spare_50=sum(t >= 50 for t in leads))
        base = scores['baseline']['timely']
        assert all(pair in base for pair in groups['timely'])
        scores[method]['lost'] = [pair for pair in base if pair not in groups['timely']]
    return scores


def divergence(a,b):
    """Earliest differing read, even for frames that never reached a release detector."""
    assert a['seed'] == b['seed']
    out = {}
    for cam in ('side','wrist'):
        first = dict(image=None, mark=None, center=None)
        for x,y in zip(a['reads'],b['reads'],strict=True):
            assert x['read'] == y['read']
            for p,q in zip(x[cam],y[cam],strict=True):
                assert p['t'] == q['t']
                if p['digest'] != q['digest'] and first['image'] is None:
                    first['image'] = x['read']
                if p['mark'] != q['mark'] and first['mark'] is None:
                    first['mark'] = x['read']
                if p['mark'] and q['mark'] and p['mark'][:2] != q['mark'][:2] and first['center'] is None:
                    first['center'] = x['read']
        out[cam] = first
    out['either'] = {k:min((o[k] for o in out.values() if o[k] is not None),default=None)
                     for k in ('image','mark','center')}
    for now in a['values']:
        if out['either']['mark'] is None or now < out['either']['mark']:
            assert a['values'][now] == b['values'][now]
    return out


def slices(a,b):
    """Per-cue reads may differ. Deadline slices use identical read times in each pair."""
    anchors = {'ready':(a['ready'],b['ready']),
               'bilateral':(a['bilateral'],b['bilateral']),
               'later':(cue(a,True),cue(b,True))}
    assert list(a['values']) == list(b['values'])
    for k,margin in (('50ms',.05),('one_read',1/30),('timely',0.)):
        t = max(z for z in a['values'] if z < a['deadline'] and a['deadline']-z >= margin)
        anchors[k] = (t,t)
    return {k:dict(read=[u,v], genuine=a['values'].get(u,{}), substitute=b['values'].get(v,{}))
            for k,(u,v) in anchors.items()}


def comparisons(inputs):
    pairs = {}
    for k in GENUINE:
        cases = []
        for seed in range(162600,162608):
            a,b = inputs[seed,k], inputs[seed,'swap30']
            diff = divergence(a,b)
            first = diff['either']['image']
            assert first is not None
            if k == 'fast':
                assert first > .064
            cases.append(dict(seed=seed, deadline=a['deadline'], diff=diff,
                              lead_ms=(a['deadline']-first)*1000, snapshots=slices(a,b)))
        stats = {}
        for where in cases[0]['snapshots']:
            bucket = stats[where] = {}
            for m in (*observer.METHODS,'displacement'):
                raw = [p['snapshots'][where] for p in cases]
                values = [(r['genuine'].get(m),r['substitute'].get(m)) for r in raw]
                valid = [(x,y) for x,y in values if x is not None and y is not None]
                item = dict(above=sum(y>x for x,y in valid), below=sum(y<x for x,y in valid),
                            tied=sum(y==x for x,y in valid), missing=len(raw)-len(valid),
                            median_mm=[1000*median(col) for col in zip(*valid)])
                if m != 'displacement':
                    item['separated'] = sum(x < observer.MIDPOINT_M <= y for x,y in valid)
                    item['reversed'] = sum(y < observer.MIDPOINT_M <= x for x,y in valid)
                bucket[m] = item
        pairs[k] = dict(cases=cases, stats=stats)
    return pairs


def load():
    files = [Path(__file__), Path(observer.__file__), Path(age.timing.score.__file__),
             Path('tests/test_fall_origin.py')]
    cases, cpu = {}, 0.
    for k in (*age.fresh.KINDS,'fast'):
        f = ROOT/f'{k}.json.gz'
        files.append(f)
        block = json.loads(gzip.decompress(f.read_bytes()))
        cpu = max(cpu, block['cumulative_cpu'])
        for p,h in block['pins'].items():
            if p.startswith(('artifacts/', 'scripts/')):
                assert sha256(Path(p).read_bytes()).hexdigest() == h
        for seed,r in enumerate(block['rows'],162600):
            assert r['seed'] == seed and r['kind'] == k
            cases[seed,k] = dict(r, values=trace(r['reads']))
    assert len(cases) == 96
    return cases, cpu, files


def main():
    cases, cpu, files = load()
    rows = list(cases.values())
    exact = []
    for r in rows:
        if r['kind'] in ('drop','nudge'):
            # The same trajectory and every delivered observation can have either label.
            control = dict(r, kind='clone_'+r['kind'], release=None, deadline=None)
            assert divergence(r,control)['either']['image'] is None
            exact.append(control)
    cohorts = dict(archive=[r for r in rows if r['kind'] != 'fast'], fast=[r for r in rows
                   if r['kind'] == 'fast'], exact=exact, combined=rows)
    report = {k:{mode:summary(group, mode) for mode in ('now','later','coincident')}
              for k,group in cohorts.items()}
    pairs = comparisons(cases)
    pins = {str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest()
            for p in files}
    data = dict(report=report, pairs=pairs, pins=pins, render_cpu=cpu, score_cpu=process_time())
    with (ROOT/'results.json').open('x') as f:
        json.dump(data, f, allow_nan=False, separators=(',',':'))
        f.write('\n')
    for group, modes in report.items():
        for mode, obs in modes.items():
            print(group,mode,[list(d['counts'].values()) for d in obs.values()])


if __name__ == '__main__':
    main()
