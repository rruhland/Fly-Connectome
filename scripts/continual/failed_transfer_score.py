"""CL477. Reissue recorded public inputs and audit every control."""
import json
from pathlib import Path
import numpy as np
from . import failed_transfer as job, six_seconds_score as check


def report():
    files = {Path(__file__), Path(check.__file__), Path(check.audit.__file__)}
    cpu = 0.
    panels = []
    stride = job.test.snapshot.restore().stride
    for slot in range(3):
        measured = job.donor(slot, files)
        success = job.ORIGINAL(slot, files)
        panel = dict(estimate=measured, earlier=success)
        for role in job.ROLES:
            path = job.ROOT/f'{role}-{slot}.json.gz'
            files.add(path)
            data, outcome = check.audit.load(path)
            assert data['role'] == role and measured == data['measured'] and data['success']==success
            assert data['twist'] == np.rad2deg(job.trial.table.ANGLES[slot]) and data['rig']=='high'
            driver = job.build(role, measured, success)
            record = data['record']
            for (x, q, *_), u in zip(record['history'], record['tape']['actions'], strict=True):
                issued = driver(None if x is None else np.asarray(x), np.asarray(q))
                np.testing.assert_array_equal(issued, u[:5])
            m = check.inspect(data, outcome, stride)
            first = next(e for e in record['tape']['events'] if e['kind']=='contact')
            if role == 'fault':
                ref = data
            assert all(ref[k]==data[k] for k in ('release','condition','case','rig'))
            m.update(angle_first=float(np.rad2deg(np.arccos(first['normal'][2]))),
                     contact_step=first['step'], prefix=check.audit.inputs(ref, data))
            if role in ('none','sign') and measured is None:
                assert record['tape']==ref['record']['tape']
            panel[role] = m
            cpu += data['cpu']
            print(slot, role, m['flights'], m['ticks'], round(m['angle_first'], 3),
                  m['peak'], m['prefix'], round(m['motor_p99'], 3))
        panels.append(panel)
    def wins(other):
        return all(p['fault']['flights']>p[other]['flights'] for p in panels[1:])
    result = dict(rows=panels, screen=wins('none') and wins('posture'), adaptation=wins('frozen'),
                  nominal=panels[0]['fault']['flights']>=panels[0]['none']['flights'], cpu=cpu,
                  pins={str(f.resolve().relative_to(Path.cwd())):job.test.snapshot.digest(f) for f in files})
    print(result['screen'], result['adaptation'], result['nominal'], cpu)
    (job.ROOT/'results.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    report()
