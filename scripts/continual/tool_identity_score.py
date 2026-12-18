"""CL479. Replay the direct controller and check paired conditional transfers."""
from pathlib import Path
import json
import numpy as np
from . import tool_identity as job, six_seconds_score as check

ROOT = job.ROOT


def report():
    files = {Path(__file__), Path(check.__file__), Path(check.audit.__file__)}
    panels = []
    stride = job.test.snapshot.restore().stride
    cpu = 0.
    for slot in range(4):
        panel = {}
        last = job.trial.donor(slot//2+1, files)
        for role in job.ROLES:
            path = ROOT/f'{role}-{slot}.json.gz'
            files.add(path)
            d, score = check.audit.load(path)
            cpu += d['cpu']
            assert d['role']==role and d['twist']==np.rad2deg(job.MOUNTS[slot])
            if role=='conditional':
                ref = d
                if slot%2:
                    assert all(d[k]==pair[k] for k in ('release','condition','case','rig','profile_sha256'))
                else:
                    pair = d
                s = d['survey']
                panel.update(angle=d['twist'], survey=s, errors={
                    k: abs(d['twist']-s[k]) if s[k] is not None else None for k in ('last','visual','pooled')})
                assert last==s['last']
                assert job.combine(last, s['visual'])==(s['pooled'],s['probability'])
                print(slot, last, s['visual'], s['pooled'], s['probability'])
            assert all(d[k]==ref[k] for k in ('release','condition','case','rig','survey'))
            step = job.build(role, last, s['visual'])
            r = d['record']
            for (x,q,*_), u in zip(r['history'], r['tape']['actions'], strict=True):
                issued = step(None if x is None else np.array(x), np.array(q))
                np.testing.assert_array_equal(issued, u[:5])
            m = check.inspect(d, score, stride)
            m['prefix'] = check.audit.inputs(ref, d)
            m['changed'] = ref['record']['tape']['actions']!=r['tape']['actions']
            panel[role] = m
            print(slot, role, m['flights'], m['ticks'], m['peak'], m['drift'], m['prefix'], round(m['motor_p99'], 3))
        panels.append(panel)
    def gain(k):
        return np.array([p['conditional']['flights']-p[k]['flights'] for p in panels])
    same = [p['survey']['probability'] for p in panels]
    identity = all(same[i]>same[i+1] and gain('carry')[i+1]>0 for i in (0,2))
    pooled = bool(min(gain('visual')[::2])>=0 and sum(gain('visual'))>0)
    online = bool(min(gain('frozen')[::2])>=0 and min(gain('frozen')[1::2])>0)
    print(identity, pooled, online, cpu)
    result = dict(rows=panels, identity=identity, pooled=pooled, online=online, cpu=cpu,
                  pins={str(f.resolve().relative_to(Path.cwd())):job.test.snapshot.digest(f) for f in files})
    (ROOT/'results.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    report()
