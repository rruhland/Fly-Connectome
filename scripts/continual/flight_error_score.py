"""CL866 replay. Check the delayed labels, issued motion, camera packets and physics."""
import json
from math import isclose, radians
from pathlib import Path
from statistics import mean
import subprocess
from time import process_time
from unittest.mock import patch

from . import flight_error as job, body_diversity_score as source

ROOT, run, sim, donor = job.ROOT, job.run, job.sim, job.donor
base, audit, timing = source.base, source.audit, source.timing


def validate(row):
    estimates = {}
    labels = []
    for t in row['trace']:
        n = t['effect']['n']
        view, note = t['obs']['shaft'], t['readout']
        log = t['flight_error']
        if log['input']:
            assert view
            factor = dict(reverse=-1, original=0, center=0, both=1, learn=1)[row['role']]
            assert isclose(log['input']['bias'], factor*sum(r['err'] for r in labels)/(2+len(labels)),
                           abs_tol=1e-12)
            expected = view['y']/(2*job.FLIGHT) if row['role'] in ('center','both','reverse') else 0
            assert isclose(log['input']['center'], expected, abs_tol=1e-12)
        if log['label']:
            old = estimates[n-1]
            assert n > 1 and (not labels or n > labels[-1]['n'])
            assert old[-1][0] < t['i'] and not t['effect']['cue']
            residual = view['vy']-mean(x for _, x in old)
            assert isclose(residual, log['label']['residual'], abs_tol=1e-12)
            labels.append(dict(n=n, tick=t['i'], err=residual))
        if view and note and not t['effect']['cue'] and n:
            estimates.setdefault(n, []).append((t['i'], view['vy']+job.JUMP*radians(note['aim'])))
    return labels


def verify(g):
    start = process_time()
    seq = iter(sim.play.read(job.path(g)))
    batch = list(donor.room.jobs(g))
    cost = json.loads(donor.pair.host.CAL.read_text())['cutoff_ms']
    mech = 'alternate' if run.alternate(g) else 'original'
    records = []
    old = iter(r for r in sim.play.read(donor.path(g)) if r['role'] == 'broad')
    with (donor.room.view(g),
          patch.object(timing.face_response, 'packets', lambda r: timing.packets(r, cost)),
          run.study.control.calibrated_engine(donor.SCRIPT, (d for c, d in batch for _ in job.ROLES)) as engine,
          subprocess.Popen(['node', str(audit.PLANT), mech], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                           text=True) as actuator):
        for (case, _), ref in zip(batch, old, strict=True):
            rows = {}
            for k in job.ROLES:
                r = rows[k] = next(seq)
                timing.timing(r, cost)
                base.hands(r)
                if k == 'original':
                    for t, u in zip(r['trace'], ref['trace']):
                        assert all(t[x] == v for x, v in u.items())
                before = rows['center' if k in ('both','reverse') else 'original']
                change = audit.comparison.match(r, before)
                labels = validate(r)
                if k in ('both','reverse','learn') and change is not None:
                    assert labels and labels[0]['tick'] < change
                act = job.wrap(donor.bind(engine, g, 'broad'), k)
                with patch.object(sim.motor.long_offer, 'LAST', job.last(case)):
                    view, info = audit.prior.verify(r, *run.arguments(case,k), act)
                if case[1] is None:
                    m = dict(seed=r['seed'], allowed=any(t['started'] for t in view['trace']),
                             wrote=any(any(t['issued']) for t in view['trace']), **info)
                    hold = None
                else:
                    m = audit.full.measure(view, info, g)
                    short = dict(view, trace=view['trace'][:75])
                    early = audit.prior.audit.panel_score.audit.base.base.evaluate(short)
                    m['movement'] = {key:early[key] for key in ('actual','target')}
                    m.update(hand=base.wrist(r), labels=labels, change=change)
                    hold = audit.hold.audit(r, actuator)
                records.append((k, m, hold))
    assert next(seq, None) is None and actuator.returncode == 0
    return records, process_time()-start


def grade(groups, waits, holds):
    result = audit.comparison.grade(groups, waits, holds, target='both')
    tests = result.pop('tests')
    result.pop('specific')
    result.pop('improved')
    checks = {}
    for k in ('original','center','reverse'):
        e = result['effects'][k]
        checks[k] = dict(early=min(e['pair']['net'], e['triple']['net']) >= 0,
                         total=e['active']['drop_best'] > 0, height=e['band']['net'] > 0,
                         permission=tests[k]['permission'] and result['scores']['both']['misses'] <= result['scores'][k]['misses'])
    checks['motion'] = dict(moving=tests['original']['moving'], settling=tests['original']['settling'])
    result['checks'] = checks
    result['passed'] = all(all(v.values()) for v in checks.values())
    result['labels'] = {k: sum(len(r['labels']) for r in v) for k,v in groups.items()}
    result['changed'] = {k: sum(r['change'] is not None for r in v) for k,v in groups.items()}
    return result


def main():
    start = process_time()
    groups, waits, holds, cpu = base.collect(job.ROLES, verify, donor.room.ROOMS)
    d = grade(groups, waits, holds)
    print(d['scores'], d['checks'], d['changed'])
    files = [ROOT/'PROTOCOL.md', Path(job.__file__), Path(__file__), job.SCALE,
             donor.STATE, donor.room.CAL, donor.ROOT/'results.json', Path(donor.__file__),
             Path('scripts/continual/body_diversity.cjs'), Path(base.__file__),
             *[job.path(i) for i in donor.room.ROOMS]]
    hashes = {str(p.resolve().relative_to(Path.cwd())):base.digest(p) for p in files}
    result = dict(d, groups=groups, waits=waits, holds=holds, hashes=hashes)
    (ROOT/'results.json').write_text(json.dumps(result, separators=(',', ':'), allow_nan=False)+'\n')
    print('CPU', cpu+process_time()-start)


if __name__ == '__main__':
    main()
