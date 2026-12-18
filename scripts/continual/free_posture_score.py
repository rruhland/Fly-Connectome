"""Reissue CL473 from public readings and compare against CL460."""
import json
from pathlib import Path
import numpy as np
from . import free_posture as job, six_seconds_score as check

ROOT = job.ROOT


def trace(d, role):
    step = job.build(role)
    agent = step.__self__.player
    r = d['record']
    count = []
    for (x, q, *_), u in zip(r['history'], r['tape']['actions'], strict=True):
        y = step(None if x is None else np.array(x), np.asarray(q))
        np.testing.assert_array_equal(y, u[:5])
        count.append(agent.model.n)
    return [count[0], count[-1]]


def report():
    files = [Path(__file__), Path(check.__file__), Path(check.audit.__file__)]
    stride = job.test.snapshot.restore().stride
    cpu = 0.
    stats = []
    for slot in (0, 1):
        panel = {}
        for root, roles in ((job.test.ROOT, job.test.ROLES), (ROOT, job.ROLES)):
            for role in roles:
                path = root/f'{role}-{slot}.json.gz'
                files.append(path)
                d, score = check.audit.load(path)
                if not panel:
                    ref = d
                assert all(ref[k] == d[k] for k in ('release', 'condition', 'case', 'rig'))
                label = 'home_'+role if root != ROOT else role
                m = check.inspect(d, score, stride)
                if root == ROOT:
                    assert d['role'] == role
                    m['pairs'] = trace(d, role)
                    cpu += d['cpu']
                    if role == 'free':
                        free = d
                    m['prefix_free'] = check.audit.inputs(free, d)
                m['prefix_original'] = check.audit.inputs(ref, d)
                panel[label] = m
                print(slot, label, m['flights'], m['ticks'], m['peak'], m['drift'], m.get('prefix_free'),
                      m['prefix_original'], round(m['motor_p99'], 3))
        stats.append(panel)
    def beats(role):
        return all(p['free']['flights'] > p[role]['flights'] for p in stats)
    passed = beats('home_hold') and beats('cold') and sum(
        p['free']['flights'] - p['home_online']['flights'] for p in stats) >= 0
    print(passed, beats('frozen'), cpu)
    report = dict(rows=stats, screen=passed, adapt=beats('frozen'), cpu=cpu,
                  pins={str(f.resolve().relative_to(Path.cwd())):job.test.snapshot.digest(f) for f in files})
    (ROOT/'results.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    report()
