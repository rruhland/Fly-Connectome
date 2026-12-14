"""CL017. Score verified flights from release, preserving censored controls."""
import json
from pathlib import Path
import numpy as np

from . import compact_switch as study
from .response_screen import read
from .early_recovery import digest


def stats(values):
    heights = [v['rise_mm'] for v in values]
    errors = [abs(r-120.) if r is not None else None for r in heights]
    counts = [v['count'] for v in values]
    return dict(errors=errors, mae=None if None in errors else float(np.mean(errors)),
                counts=counts, tens=sum(x >= 10 for x in counts),
                survivors=sum(v['reason'] is None for v in values),
                zeros=counts.count(0), clearance_mm=min(v['clearance_mm'] for v in values))


def group(values):
    summary = {k: stats(v) for k,v in values.items()}
    ramp = summary['ramp']
    comparisons = {}
    for k in ('three','table'):
        ref = summary[k]
        comparisons[k] = dict(height=study.feedback.better(ramp['errors'], ref['errors'], .8, 3),
                              tens=ramp['tens'] >= ref['tens'],
                              survivors=ramp['survivors'] >= ref['survivors'])
    return dict(roles=summary, comparisons=comparisons,
                passed=all(all(v.values()) for v in comparisons.values()),
                advantage=ramp['tens']-summary['static']['tens'])


def evaluate(root, plan, cap):
    protocol = read(plan)
    files = [plan, Path(__file__), Path(study.__file__), Path(study.base.__file__),
             Path(study.feedback.__file__)]
    trials, panels, differences = {}, {}, {}
    for panel in ('native', 'shift'):
        trials[panel] = {k: [] for k in protocol['roles']}
        differences[panel] = []
        for i, (seed, shift) in enumerate(protocol['jobs']):
            controls, first = {}, []
            for k in protocol['roles']:
                path = root/f'{panel}-{i}-{k}.json.gz'
                files.append(path)
                data = read(path)
                assert data['role'] == k and data['plan'] == digest(plan)
                tape, proof = data['trial'], data['proof']
                assert tape['ticks'] == len(data['history']) == len(tape['actions'])
                assert tape['ticks'] <= cap and (tape['reason'] or tape['ticks'] == cap)
                assert tape['seed'] == seed and tape['view'] == 'wrist'
                expected = {} if panel == 'native' else shift
                assert all(v == expected.get(name, 0 if name == 'delay_steps' else 1.)
                           for name, v in tape['physics'].items())
                assert np.max(np.abs(tape['actions'])) <= .35
                assert not np.any(np.asarray(tape['actions'])[:, 5])
                contact = next((e for e in tape['events'] if e['kind']=='contact'),None)
                if k in ('ramp','static'):
                    first.append(contact)
                if k == 'static':
                    assert data['final']['trials'] == 0
                controls[k] = tape['actions']
                trials[panel][k].append(dict(seed=seed, rise_mm=study.feedback.first_flight(data),
                    count=study.base.consecutive([idx for idx,_ in proof['verified']]),
                    score=tape['score'], reason=tape['reason'], ticks=tape['ticks'],
                    clearance_mm=proof['blade_gripper_m']*1000,
                    observations=sum(row[2] is not None for row in data['history']),
                    initial_tick=None if not data['log'] else data['log'][0]['t'],
                    updates=data['final']['trials']))
            assert first[0] == first[1]
            changes = {k:study.feedback.first_difference(controls['ramp'], controls[k])
                       for k in ('table','three','static')}
            if first[0] is not None:
                assert changes['static'] is None or changes['static'] >= first[0]['step']
            differences[panel].append(changes)
        panels[panel] = group(trials[panel])
    gains = [p['advantage'] for p in panels.values()]
    return dict(panels=panels, rows=trials, first_differences=differences,
                advance=all(p['passed'] for p in panels.values()),
                updates=min(gains)>=0 and sum(gains)>=2,
                pins={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files})


def report():
    return evaluate(study.ROOT, study.PLAN, read(study.PLAN)['cap'])


if __name__ == '__main__':
    result = report()
    (study.ROOT/'results.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(result['advance'], result['updates'])
    for k,p in result['panels'].items():
        print(k, p['comparisons'], p['advantage'])
        for role, a in p['roles'].items():
            print(role, a['counts'], a['mae'], a['survivors'])
