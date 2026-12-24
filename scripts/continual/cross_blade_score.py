"""CL781. Verify public prefixes, matched pitch receipts and closed-loop outcomes."""
from hashlib import sha256
import json
from math import ceil, floor
from statistics import median
from time import process_time
from unittest.mock import patch

from . import cross_blade as study, lift_interval_score as audit

teacher, sim = study.teacher, study.sim
TICK = 360 / 4096
SOURCES = ('own', 'crossed', 'rigid', 'flex')


def conflict(rigid, flex):
    """Compare public history through the first differing decision, inclusive."""
    opening = rigid['plan']['start']
    same_obs = same_body = same_request = True

    def public(r):
        return {k: v for k, v in (r['readout'] or {}).items() if k not in ('teacher', 'change')}

    for i, (x, y) in enumerate(zip(rigid['trace'], flex['trace'], strict=True)):
        same_obs &= x['obs'] == y['obs']
        # The true measured angles being equal suffices for equal encoder readings.
        same_body &= x['measured'] == y['measured']
        same_request &= public(x) == public(y)
        if x['issued'] != y['issued']:
            return dict(seed=rigid['seed'], offset=i-opening, same_obs=same_obs,
                        same_body=same_body, same_request=same_request,
                        same_public=same_obs and same_body)
    return dict(seed=rigid['seed'], offset=None)


def horizon(row):
    return ceil(row['contacts'][1]['time'] * 30 - 1.e-8) + 15 if len(row['contacts']) > 1 else None


def compliance(row, donor, ref):
    plan = donor['plan']
    assert row['plan'] == plan
    start, targets = plan['start'], plan['targets']
    end = start + len(targets)
    assert 0 < start < end <= len(row['trace'])
    trace, source = row['trace'], donor['trace']
    assert trace[:start] == ref['trace'][:start]
    assert trace[start]['obs'] == ref['trace'][start]['obs']
    assert trace[start]['measured'] == ref['trace'][start]['measured']

    def gate(r):
        return next((i for i, t in enumerate(r) if t['obs']['allowed']), None)

    def opening(r):
        return next((i for i, t in enumerate(r) if t['opening']), None)

    requested = clipped = post = changed = other = 0
    old = [0.] * 5
    for i, t in enumerate(trace):
        u = t['issued']
        assert len(u) == 5 and all(x/TICK == round(x/TICK) and abs(x) <= 34*TICK for x in u)
        assert all(abs(x-y) <= 8*TICK for x, y in zip(u, old))
        if not t['obs']['allowed'] or t['stopped']:
            assert u == old
        old = u
        if start <= i < end:
            v = source[i]['issued']
            changed += u[1:4] != v[1:4]
            other += (u[0], u[4]) != (v[0], v[4])
        action = (t['readout'] or {}).get('teacher')
        if action is None:
            continue
        assert start <= i < end and action == targets[i-start]
        assert t['obs']['allowed'] and not t['stopped']
        requested += 1
        clipped += [floor(x/TICK + .5)*TICK for x in action] != u[1:4]
        post += len(row['contacts']) > 1 and t['i']/30 > row['contacts'][1]['time']
    return dict(requests=len(targets), missing=len(targets)-requested, clipped=clipped, post=post,
                changed=changed, other=other, same_gate=gate(trace) == gate(source),
                same_prior=trace[start-1]['issued'] == source[start-1]['issued'],
                same_opening=opening(trace) == opening(source) == start,
                same_horizon=horizon(ref) == end, actual_horizon=horizon(row) == end,
                same_length=end == horizon(donor),
                exact=not (changed or clipped or post or requested != len(targets)))


def measure(row, donor, ref):
    r = audit.metrics(row, ref)
    second = row['contacts'][1] if len(row['contacts']) > 1 else None
    def delta(key):
        if second and len(ref['contacts']) > 1:
            return 1000 * (second[key] - ref['contacts'][1][key])
    hit_delta = None
    if second and len(donor['contacts']) > 1:
        hit_delta = 1000 * (second['time'] - donor['contacts'][1]['time'])
    return dict(r, source_flex=donor['flex'], compliance=compliance(row, donor, ref),
                speed_delta=delta('speed'), rise_delta=delta('rise'), hit_delta_ms=hit_delta,
                triggers=row['trace'][-1]['events'])


def load(verify=True):
    groups = {'original': []}
    groups.update({f'{name}_{role}': [] for name in SOURCES for role in teacher.ROLES})
    conflicts, hashes = [], {}
    with patch.object(sim.motor.long_offer, 'LAST', 59), \
            patch.object(sim.play.desk, 'World', sim.law('low')), \
            sim.play.engine(teacher.SCRIPT) as engine, sim.play.engine(sim.SCRIPT) as baseline:
        for part in range(4):
            path = study.ROOT / f'part-{part}.json.gz'
            hashes[str(path)] = sha256(path.read_bytes()).hexdigest()
            rows = sim.play.read(path)
            for row, (key, ref, own, donor) in zip(rows, study.cases(part), strict=True):
                role = donor['role']
                assert row['role'] == role and row['source_flex'] == donor['flex']
                assert all(row[k] == v for k, v in key.items())
                if role == teacher.ROLES[0]:
                    if verify:
                        audit.verify(ref, baseline)
                    groups['original'].append(audit.metrics(ref, ref))
                if role == 'extra_speed' and not own['flex']:
                    conflicts.append(conflict(own, donor))
                for assignment, observed, source in [('own', own, own), ('crossed', row, donor)]:
                    if verify:
                        audit.verify(observed, teacher.exchange(engine, source['plan']))
                    r = measure(observed, source, ref)
                    blade = 'flex' if source['flex'] else 'rigid'
                    groups[f'{assignment}_{role}'].append(r)
                    groups[f'{blade}_{role}'].append(r)
    for group in groups.values():
        assert len(group) == 16
        assert [(r['seed'], r['flex']) for r in group] == [(r['seed'], r['flex']) for r in groups['original']]
    return groups, conflicts, hashes


def summarize(rows):
    result = audit.summarize(rows)
    if 'compliance' in rows[0]:
        result['compliance'] = {k: sum(r['compliance'][k] for r in rows) for k in rows[0]['compliance']}
        for key in ('speed_delta', 'rise_delta'):
            values = [r[key] for r in rows if r[key] is not None]
            result[key] = median(values) if values else None
    return result


def grade(groups):
    scores = {k: summarize(rows) for k, rows in groups.items()}
    effects, checks = {}, {}
    for name in SOURCES:
        extra, held = f'{name}_extra_speed', f'{name}_hold_speed'
        comparisons = ['original', held] + ([] if name == 'own' else ['own_extra_speed'])
        effects[name] = {k: audit.paired.contrast(groups[extra], groups[k]) for k in comparisons}
        if name not in ('rigid', 'flex'):
            continue
        a, b = effects[name]['original'], effects[name][held]
        matched = all(scores[k]['compliance']['exact'] == 16 and not scores[k]['early']
                      for k in [extra, held, 'own_extra_speed', 'own_hold_speed'])
        checks[name] = dict(matched=matched, passed=matched and a['triple'] >= 3 and
                            b['triple'] >= 2 and a['triple_flex'] > 0 and
                            min(a['triple_trim'], b['triple_trim']) > 0 and min(a['net'], b['net']) >= 0)
    return dict(scores=scores, effects=effects, checks=checks)


def report(verify=True):
    groups, conflicts, hashes = load(verify)
    keys = ('seed', 'flex', 'source_flex', 'role', 'sign', 'triggers', 'swap', 'mode', 'compliance',
            'hit_delta_ms', 'speed_delta', 'rise_delta', 'active', 'end', 'ready')
    crossed = [{k: r[k] for k in keys} for role in teacher.ROLES for r in groups[f'crossed_{role}']]
    return dict(grade(groups), conflicts=conflicts, crossed=crossed, hashes=hashes)


if __name__ == '__main__':
    start = process_time()
    data = report()
    (study.ROOT / 'results.json').write_text(json.dumps(data, allow_nan=False, indent=2) + '\n')
    print(data['checks'])
    print('Python CPU', process_time()-start)
