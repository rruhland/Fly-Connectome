"""Independently reconstruct the table lesson and score native transfer."""
import json
from pathlib import Path
import sys
import numpy as np
from . import table_mount as trial, six_seconds_score as check


def inspect(agent, slot, role, files, measured):
    path = agent.ROOT/f'{role}-{slot}.json.gz'
    files.add(path)
    data, outcome = check.audit.load(path)
    assert data['role'] == role and measured == data['measured']
    assert data['twist'] == np.rad2deg(trial.table.ANGLES[slot])
    driver = agent.build(role, measured)
    record = data['record']
    for (x, q, *_), u in zip(record['history'], record['tape']['actions'], strict=True):
        issued = driver(None if x is None else np.asarray(x), np.asarray(q))
        np.testing.assert_array_equal(issued, u[:5])
    result = check.inspect(data, outcome, trial.test.snapshot.restore().stride)
    first = next(e for e in record['tape']['events'] if e['kind']=='contact')
    result.update(angle_first=float(np.rad2deg(np.arccos(first['normal'][2]))),
                  contact_step=first['step'])
    return data, result


def report(translated):
    if translated:
        from . import tool_coordinates as agent
    else:
        agent = trial
    files = {Path(__file__), Path(check.__file__), Path(check.audit.__file__)}
    cpu = 0.
    panels = []
    for slot in range(3):
        measured = trial.donor(slot, files)
        source = trial.table.load(trial.table.ROOT/f'live-{slot}.json.gz', files)['rows'][0]
        panel = dict(measured=measured, launch=source['id'], legal=bool(source['side']))
        ref = check.audit.load(trial.ROOT/f'none-{slot}.json.gz')[0]
        files.add(trial.ROOT/f'none-{slot}.json.gz')
        for role in agent.ROLES:
            d, m = inspect(agent, slot, role, files, measured)
            assert all(ref[k] == d[k] for k in ('release', 'condition', 'case', 'rig'))
            if panel.get(agent.ROLES[0]) is None:
                first = d
            m['prefix_none'] = check.audit.inputs(ref, d)
            m['prefix_first'] = check.audit.inputs(first, d)
            cpu += d['cpu']
            panel[role] = m
            print(slot, role, m['flights'], m['ticks'], round(m['angle_first'], 3), m['peak'], m['drift'],
                  m['prefix_none'], m['prefix_first'], round(m['motor_p99'], 3))
        if translated:
            for role in ('hold', 'carry', 'none'):
                prev, panel[role] = inspect(trial, slot, role, files, measured)
                assert all(prev[k]==d[k] for k in ('release', 'condition', 'case', 'rig'))
                check.audit.inputs(first, prev)
        panels.append(panel)
    target = agent.ROLES[0]
    def wins(other):
        return all(p[target]['flights']>p[other]['flights'] for p in panels[1:])
    required = ('carry', 'opposite', 'hold') if translated else ('none', 'wrong', 'hold')
    screen = all(map(wins, required)) and panels[0][target]['flights']>=panels[0]['none']['flights']
    report = dict(rows=panels, screen=screen, magnitude=wins('sign'), cpu=cpu,
                  pins={str(f.resolve().relative_to(Path.cwd())):trial.test.snapshot.digest(f) for f in files})
    if translated:
        report.update(active=wins('posture'), adaptation=wins('frozen'))
    print(screen, report['magnitude'], report.get('active'), report.get('adaptation'), cpu)
    (agent.ROOT/'results.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    report('--translated' in sys.argv)
