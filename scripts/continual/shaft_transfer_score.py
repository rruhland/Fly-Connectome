"""CL957. Reconstruct memory, check replay and score fresh room sequences."""
import json
from math import isclose
from pathlib import Path
from time import process_time

import numpy as np

from . import shaft_transfer as study
from .shaft_transfer import ROOT, ROLES, CAL, trial, job, prior
from .shaft_learning_score import score


def verify(g):
    with study.experiment():
        return score.verify(g)


def audit(rows):
    xx, xy = study.archive()
    start = xy/xx
    output = []
    assert len(rows) == 5*len(ROLES)
    for j in range(5):
        batch = rows[len(ROLES)*j:len(ROLES)*(j+1)]
        assert [r['role'] for r in batch] == list(ROLES)
        for r in batch:
            role = r['role']
            assert r['offer'] == j and r['prefix'] == batch[0]['prefix']
            x, y = (xx, xy) if role == 'broad' else (.038**2, 0.)
            count = 0
            for at, t in enumerate(r['trace']):
                log = t['steering']
                c = {'locked': start, 'center': 1/(2*trial.FLIGHT), 'original': 0.}.get(role, y/x)
                assert isclose(log['coefficient'], c, abs_tol=1.e-10)
                if log['lesson']:
                    assert role in ('broad', 'reset')
                    m = log['lesson']
                    assert m['source']+1 < at
                    x += m['position']**2
                    y += m['position']*m['target']
                    count += 1
                    assert isclose(m['coefficient'], y/x, abs_tol=1.e-10)
            if role == 'broad':
                xx, xy = x, y
            output.append(dict(seed=r['seed'], role=role, first=r['trace'][0]['steering']['coefficient'],
                               last=y/x if count else c, labels=count))
    return output


def compare(groups, scores, motion, waits, k, ref):
    a, b = scores[k], scores[ref]
    rows = []
    for r, v in zip(groups[k], groups[ref], strict=True):
        assert r['seed'] == v['seed']
        rows.append(dict(seed=r['seed'], group=r['group'], active=sum(r['active'])-sum(v['active']),
                         missed=r['gate'] is None and v['gate'] is not None))
    net = sum(r['active'] for r in rows)
    room = [sum(r['active'] for r in rows if r['group'] == g) for g in range(4)]
    checks = dict(gain=net-max(r['active'] for r in rows)>0,
                  early=a['pair'] >= b['pair'] and a['triple'] >= b['triple'],
                  permission=not motion[k]['early'] and not any(r['missed'] for r in rows)
                  and not any(t['allowed'] or t['wrote'] for t in waits[k]),
                  moving=score.audit.prior.audit.audit.movement(motion[k], motion[ref]))
    return dict(net=net, room=room, drop_room=net-max(room), checks=checks, passed=all(checks.values()))


def grade(groups, waits, holds):
    assert all(len(rows) == 16 for rows in groups.values()) and all(len(rows) == 4 for rows in waits.values())
    result = score.audit.comparison.grade(groups, waits, holds, target='broad')
    scores, motion = result['scores'], result['motion']
    effects = {k: {ref:compare(groups, scores, motion, waits, k, ref) for ref in ROLES if ref != k}
               for k in ('broad', 'reset', 'locked')}
    d = effects['broad']
    memory = d['original']['passed'] and all(d[k]['passed'] and d[k]['drop_room']>0 for k in ('reset', 'locked'))
    def totals(rows):
        def hits(condition):
            return sum(sum(r['active']) for r in rows if condition(r))
        return dict(first=hits(lambda r: r['offer']==0), later=hits(lambda r: r['offer']!=0),
                    levels=[hits(lambda r:r['level']==level) for level in (.74, .83)],
                    tools=[hits(lambda r:r['flex']==flex) for flex in (False, True)])
    result.update(contrasts=effects, memory=memory, subsets={k:totals(rows) for k, rows in groups.items()})
    return result


def main():
    start = process_time()
    files = {Path(__file__), Path(study.__file__), Path(trial.__file__), ROOT/'PROTOCOL.md', CAL, prior.STATE,
             Path(job.__file__), Path(score.__file__), Path(job.room.__file__), Path(score.audit.comparison.__file__),
             Path('scripts/continual/flight_error.py'), Path('artifacts/cl666_motion_frame/results.json')}
    records = []
    for g in range(4):
        files.update(p/f'part-{g}.json.gz' for p in (trial.ROOT, ROOT))
        for _, (r, estimate) in study.jobs(g):
            assert job.run.study.infer([r])[0]['local'] == estimate
        records.append(audit(job.sim.play.read(ROOT/f'part-{g}.json.gz')))
    groups, waits, holds, cpu = score.base.collect(ROLES, verify, job.room.ROOMS)
    result = grade(groups, waits, holds)
    result.update(groups=groups, waits=waits, holds=holds, records=records, cpu=cpu+process_time()-start,
                  pins={str(p.resolve().relative_to(Path.cwd())): score.base.digest(p) for p in files})
    (ROOT/'results.json').write_text(json.dumps(result, allow_nan=False)+'\n')
    for k, s in result['scores'].items():
        m = result['motion'][k]
        print(k, s['pair'], s['triple'], s['all_active'], s['median_run'], s['target_hits'], s['ends'],
              m['reversals_per_s'], m['motion']['actual']['jerk_per_speed'], result['subsets'][k])
    print(result['memory'], result['contrasts']['broad'], result['cpu'])


if __name__ == '__main__':
    main()
