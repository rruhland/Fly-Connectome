"""CL948. Measure paddle motion on replay, outside the learner."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import json
import sys

import numpy as np

from . import impact_slope as run
from .drop_memory_score import audit, verify, check, study, job
from .impact_slope import base, ROOT, ROLES
from .ready_response_score import check_response


def at_hit(world):
    hit = world.hits[1]
    t = hit['time']
    frame = world.sample(t)
    n = frame.rotation[:, 2]
    times = np.array(world.times)
    use = np.where(abs(times-t) <= .04)[0]
    assert times[use[0]] <= t-1/30 and times[use[-1]] >= t+1/30
    z = [world.rig.face(world.frames[i])[2] for i in use]
    heights = np.interp(t+np.arange(-1, 2)/30, times[use], z)
    return dict(acceleration=float(np.diff(heights, n=2)[0]*900), speed=hit['speed'],
                pitch=float(np.degrees(np.arctan2(n[1], n[2]))), rise=hit['rise'], time=t)


def validate(role):
    files = {Path(__file__), Path(run.__file__), run.SCRIPT, Path(verify.__file__),
             Path(check.__file__), Path(base.sim.play.desk.__file__), Path(sys.modules[check_response.__module__].__file__)}
    rows, waits, memory = [], [], []
    start = process_time()
    cpu = 0.
    desk = base.sim.play.desk
    original = desk.World.advance
    captured = []

    def measure(self, i, steps):
        original(self, i, steps)
        if i == 59 and len(self.hits) >= 2:
            captured.append(at_hit(self))

    with run.experiment(), patch.object(desk.World, 'advance', measure):
        for g in range(4):
            data = audit.load(base.path(role, g), files)
            cpu += data['cpu']
            with base.base.setup(g):
                for r, case in zip(data['rows'], base.prior.cases(g, files), strict=True):
                    key, level, angle, j, old = case
                    assert old['prefix'] == r['prefix'] and r['remembered'] == len(memory)
                    captured.clear()
                    with run.player(g, role, memory) as engine, patch.object(study.ready, 'prepared',
                            lambda *args: job.prepared(*args, key['sign'])):
                        v, info = check.verify(r, key, level, angle, j, role, old['estimate'], engine)
                    check_response(base.base.move(g%2, key['sign']), v, 'cold')
                    base.remember(memory, *base.public(r))
                    if level is None:
                        waits.append(dict(seed=v['seed'], allowed=any(t['started'] for t in v['trace']),
                                          wrote=any(any(t['issued']) for t in v['trace'])))
                        continue
                    m = verify.panel_score.metrics(v)
                    m['motion'] = check.measured_motion(v)
                    reads = [t['readout'] for t in v['trace'] if t.get('readout') and t['readout']['h'] > .5]
                    assert all(d['slope'] == (-3, 0, 3)[ROLES.index(role)] for d in reads)
                    assert len(captured) == int(len(v['contacts']) >= 2)
                    rows.append(dict(m, group=g, offer=j, applied=len(reads),
                                     second=captured[0] if captured else None, **info))
            assert memory == data['fits']
    base.sim.play.save(ROOT/f'{role}.json.gz', dict(groups=rows, waits=waits, cpu=cpu+process_time()-start,
        pins={str(p.resolve().relative_to(Path.cwd())): audit.digest(p) for p in files}))


def grade(groups, waits):
    scores = {k: verify.panel_score.summary(rows) for k, rows in groups.items()}
    effects = {k: verify.comparison(groups['negative'], rows) for k, rows in groups.items() if k != 'negative'}
    for rows in groups.values():
        assert [r['seed'] for r in rows] == [r['seed'] for r in groups['negative']]
    paired = [i for i, r in enumerate(groups['negative']) if r['applied'] and
              all(groups[k][i]['second'] and groups[k][i]['applied'] for k in ROLES)]
    def column(role, field):
        return np.array([groups[role][i]['second'][field] for i in paired])
    acc = {k: column(k, 'acceleration') for k in ROLES}
    summaries = {k: {f: float(np.median(column(k, f))) for f in ('acceleration', 'speed', 'pitch', 'rise')}
                 for k in ROLES}
    mad = {f: float(np.median(abs(column('negative', f)-column('flat', f)))) for f in ('speed', 'pitch')}
    lower = int(sum(acc['negative'] < acc['flat']))
    a = scores['negative']
    checks = dict(comparable=len(paired) == 10, lower=lower >= 7,
                  signed=np.median(acc['negative']).item() < 0 < np.median(acc['positive']).item(),
                  speed=mad['speed'] <= .040, pitch=mad['pitch'] <= 1,
                  release=not a['early'] and not any(t['allowed'] or t['wrote'] for t in waits['negative']))
    for k in ('flat', 'cold'):
        b = scores[k]
        checks[k] = (all(a[f] >= b[f] for f in ('pair', 'triple', 'all_active')) and
                     a['ends'].get('edge', 0) <= b['ends'].get('edge', 0) and
                     not effects[k]['new_misses'] and verify.audit.movement(a, b))
    return dict(scores=scores, effects=effects, passed=all(checks.values()), checks=checks,
                paired=[groups['negative'][i]['seed'] for i in paired], median=summaries, lower=lower,
                median_abs_change=mad)


def main():
    files = {Path(__file__), Path(run.__file__)}
    groups, waits = {}, {}
    cpu = 0.
    for role in ROLES:
        data = audit.load(ROOT/f'{role}.json.gz', files)
        groups[role], waits[role] = data['groups'], data['waits']
        cpu += data['cpu']
    groups['cold'] = audit.load(base.prior.ROOT/'results.json', files)['groups']['cold']
    result = grade(groups, waits)
    result.update(cpu=cpu, pins={str(p.resolve().relative_to(Path.cwd())): audit.digest(p) for p in files})
    (ROOT/'results.json').write_text(json.dumps(result, allow_nan=False)+'\n')
    for k, s in result['scores'].items():
        print(k, s['active'], s['pair'], s['triple'], s['all_active'], s['target_hits'], s['ends'],
              s['reversals_per_s'], s['motion']['actual']['jerk_per_speed'])
    print(result['checks'], result['median'], result['lower'], result['median_abs_change'], cpu)


if __name__ == '__main__':
    validate(sys.argv[1]) if len(sys.argv) > 1 else main()
