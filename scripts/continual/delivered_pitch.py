"""CL954. A public optical test of pitch credit, independent of simulated contact."""
from collections import defaultdict
import json
from math import radians
from pathlib import Path
from statistics import mean
from time import process_time

from . import flex_switch as trial

ROOT = Path('artifacts/cl954_delivered_pitch')
METHODS = ('delivered', 'request', 'reverse', 'early', 'late', 'unchanged')


def evidence(trace, origin):
    velocities, requests, cues = defaultdict(list), {}, {}
    q = [sum(t['encoder'])-sum(origin[1:4]) for t in trace]
    for j, t in enumerate(trace):
        effect, view, note = t['effect'], t['obs']['shaft'], t.get('readout')
        n = effect['n']
        if not n or t['stopped'] or not t['started']:
            continue
        if effect['cue']:
            cues.setdefault(n, (j, effect['cue']['rise']))
        else:
            if view:
                velocities[n].append((j, view['vy']))
            if note and 0 < note['h'] <= 1:
                requests[n] = (j, note['h'], note['aim'])
    records = []
    for n, (at, speed) in cues.items():
        if n not in requests or not velocities[n] or not velocities[n+1]:
            continue
        j, h, aim = requests[n]
        first = velocities[n+1][0][0]
        if not (0 < j < at and max(at, j+2) < first):
            continue
        def angle(i):
            return (1-h)*q[i]+h*q[i+1]
        angles = dict(request=aim, delivered=angle(j), early=angle(j-1), late=angle(j+1),
                      unchanged=0., reverse=2*aim-angle(j))
        before, after = [mean(v for _, v in velocities[k]) for k in (n, n+1)]
        observed = 1000*(after-before)
        pred = {k: 2000*speed*radians(v) for k, v in angles.items()}
        records.append(dict(n=n, read=j, available=max(at, j+2), first=first, rise=speed, angles=angles,
                            before=before, after=after, observed=observed, predicted=pred,
                            error={k: abs(v-observed) for k, v in pred.items()}))
    return dict(cues=len(cues), records=records)


def metrics(rows):
    used = [r for r in rows if r['records']]
    if not used:
        return None
    errors = {k: mean(mean(m['error'][k] for m in r['records']) for r in used) for k in METHODS}
    passed = errors['delivered'] <= .90*min(errors[k] for k in ('request', 'reverse', 'unchanged')) and \
        errors['delivered'] < min(errors['early'], errors['late'])
    return dict(eligible=len(used), cues=sum(r['cues'] for r in rows), n=sum(len(r['records']) for r in used),
                errors=errors, passed=passed)


def contrasts(rows):
    index = {(r['seed'], r['role']): {m['n']: m for m in r['records'] if m['n'] <= 3} for r in rows}
    results = []
    for seed, role in index:
        if role != 'broad':
            continue
        a, b = index[seed, role], index[seed, 'fixed']
        matched = sorted(a.keys() & b.keys())
        if matched:
            results.append(dict(seed=seed, matched=matched, observed=sum(a[n]['observed']-b[n]['observed']
                                for n in matched), predicted={k: sum(a[n]['predicted'][k]-b[n]['predicted'][k]
                                for n in matched) for k in METHODS}))
    return results


def evaluate(data):
    return dict(overall=metrics(data), rooms=[metrics([r for r in data if r['group'] == g]) for g in range(4)],
                early=contrasts(data), rows=data)


def main():
    start = process_time()
    files = {Path(__file__), ROOT/'PROTOCOL.md', Path(trial.__file__)}
    result = {}
    for key, root in [('previous', trial.prior.ROOT), ('swapped', trial.ROOT)]:
        data = []
        for g in range(4):
            path = root/f'part-{g}.json.gz'
            files.add(path)
            for r in trial.job.sim.play.read(path):
                if r['level'] is not None and r['role'] in trial.ROLES:
                    data.append(dict(group=g, role=r['role'], seed=r['seed'],
                                     **evidence(r['trace'], r['prefix']['origin'])))
        result[key] = evaluate(data)
        print(key, result[key]['overall'])
        print([(m['seed'], round(m['observed']), round(m['predicted']['delivered']),
                round(m['predicted']['request'])) for m in result[key]['early']])
    result.update(cpu=process_time()-start, pins={str(p.resolve().relative_to(Path.cwd())):
                  trial.score.base.digest(p) for p in files})
    (ROOT/'results.json').write_text(json.dumps(result, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
