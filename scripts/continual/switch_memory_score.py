"""Audit causal order, estimate reuse and drop responses after two tool switches."""
import json
from pathlib import Path
from unittest.mock import patch
import numpy as np
from . import switch_memory as job, six_seconds_score as check

ROOT = job.ROOT


def report():
    files = {Path(__file__), Path(check.__file__), Path(check.audit.__file__)}
    rows = job.stream(files)
    for k in job.STOPS:
        with patch.object(job, 'SLOTS', job.SLOTS[:k+1]):
            assert rows[:k+1] == job.stream(files)
        assert all(not r['paid'] and r['value'] is not None for r in rows[k-1:k+1])
    angles = np.rad2deg(job.study.trial.table.ANGLES)[job.SLOTS]
    errors = {key:np.abs(angles-[row[key] for row in rows]) for key in job.ROLES[:-1]}
    mae = {k:float(v.mean()) for k, v in errors.items()}
    recall = {k:v[[18, 22]].tolist() for k, v in errors.items()}
    print(mae, recall)
    stride = job.study.test.snapshot.restore().stride
    cpu = 0.
    panels = []
    for slot, k in enumerate(job.STOPS, 1):
        panel = {}
        print(slot, rows[k])
        for role in (*job.ROLES, 'none', 'success'):
            path = (ROOT if role in job.ROLES else job.study.ROOT)/f'{role}-{slot}.json.gz'
            files.add(path)
            data, outcome = check.audit.load(path)
            assert data['role']==role and data['twist']==angles[k]
            if role=='all':
                ref = data
            assert all(ref[v]==data[v] for v in ('release','condition','case','rig'))
            m = check.inspect(data, outcome, stride)
            if role in job.ROLES:
                value = rows[k]['all' if role=='posture' else role]
                assert data['index']==k and data['measured']==value
                step = job.study.motor.build('posture' if role=='posture' else 'online', value)
                r = data['record']
                for (x, q, *_), u in zip(r['history'], r['tape']['actions'], strict=True):
                    issued = step(None if x is None else np.array(x), np.array(q))
                    np.testing.assert_array_equal(issued, u[:5])
                cpu += data['cpu']
            m['prefix'] = check.audit.inputs(ref, data)
            panel[role] = m
            print(slot, role, m['flights'], m['ticks'], m['peak'], m['prefix'], round(m['motor_p99'], 3))
        panels.append(panel)
    def gain(role):
        return [p['all']['flights']-p[role]['flights'] for p in panels]
    fault = min(gain('none')+gain('wins'))>0 and mae['all']<mae['wins']
    mixture = all(sum(gain(k))>0 and min(gain(k))>=0 and mae['all']<mae[k] for k in ('last', 'median'))
    active = min(gain('posture'))>0
    print(fault, mixture, active, cpu)
    result = dict(panels=panels, stream=rows, mae=mae, recall=recall, fault=fault, mixture=mixture,
                  active=active, cpu=cpu,
                  pins={str(f.resolve().relative_to(Path.cwd())):job.study.test.snapshot.digest(f) for f in files})
    (ROOT/'results.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    report()
