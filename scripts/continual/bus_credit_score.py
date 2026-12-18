"""CL481. Reconstruct all writes from sensors, record actual causal divergence."""
from pathlib import Path
import json
import numpy as np
from . import bus_credit as study, six_seconds_score as check

ROOT = study.ROOT


def report():
    files = {Path(__file__), Path(check.__file__), Path(check.audit.__file__)}
    panels = []
    stride = study.job.test.snapshot.restore().stride
    cpu = 0.
    for slot in range(4):
        panel, controls = {}, {}
        for role in ('conditional','frozen', *study.ROLES):
            new = role in study.ROLES
            path = (ROOT if new else study.job.ROOT)/f'{role}-{slot}.json.gz'
            files.add(path)
            d, score = check.audit.load(path)
            assert d['role']==role
            if role=='conditional':
                ref = d
            assert all(d[k]==ref[k] for k in ('release','condition','case','rig','survey','twist'))
            m = check.inspect(d, score, stride)
            r = d['record']
            if new:
                cpu += d['cpu']
                act = study.build(role, d['survey']['last'], d['survey']['visual'])
                for (x,q,*_), u in zip(r['history'], r['tape']['actions'], strict=True):
                    issued = act(None if x is None else np.array(x), np.array(q))
                    np.testing.assert_array_equal(issued, u[:5])
                m['first_changed'] = {}
                for name, control in controls.items():
                    t = check.audit.inputs(control, d)
                    m['first_changed'][name] = t if t<min(len(r['history']), len(control['record']['history'])) else None
                m.update(held=len(r['history'])//2, missed_images=sum(x=='missing' for x in r['views']),
                         pairs=act.__self__.teacher.n)
            else:
                controls[role] = d
            panel[role] = m
            print(slot, role, m['flights'], m['peak'], m.get('first_changed'), round(m['motor_p99'], 3))
        panels.append(panel)
    def contrast(role):
        g = [p['spread']['flights']-p[role]['flights'] for p in panels]
        guard = all(p[role]['flights']<3 or p['spread']['flights']>=3 for p in panels)
        return dict(total=sum(g), without_best=sum(g)-max(0, max(g)), guarded=guard)
    gains = {k:contrast(k) for k in ('conditional','frozen','midpoint','literal')}
    passed = all(gains[k]['without_best']>0 and gains[k]['guarded'] for k in ('conditional','frozen'))
    ablation = all(gains[k]['total']>0 for k in ('midpoint','literal'))
    print(gains, passed, ablation, cpu)
    result = dict(rows=panels, gains=gains, passed=passed, ablation=ablation, cpu=cpu,
                  pins={str(f.resolve().relative_to(Path.cwd())):study.job.test.snapshot.digest(f) for f in files})
    (ROOT/'results.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')


if __name__=='__main__':
    report()
