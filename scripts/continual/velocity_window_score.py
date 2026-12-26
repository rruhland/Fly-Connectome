"""CL1501. Paired scores and forecast-window delivery diagnostic."""
from pathlib import Path
import json
import numpy as np
from .velocity_window import trial, ROLES, ROOT


def assess(rows,material):
    x = [dict(id=r['id'],game=r['game'],leg=r['leg'],arms=r[material]['arms']) for r in rows]
    stats = trial.report(x,ROLES)
    for name,row in stats.items():
        row['stable'] = sum(all(c['arms'][name]['wins']) for c in x)
        row['robust_gains'] = [c['id'] for c in x if all(c['arms'][name]['wins'])
                               and not all(c['arms']['prior']['wins'])]
        row['robust_losses'] = [c['id'] for c in x if all(c['arms']['prior']['wins'])
                                and not all(c['arms'][name]['wins'])]
        v = np.array([c['arms'][name]['speed'] for c in x if c['arms'][name]['speed'] is not None])
        row['speed'] = dict(n=len(v),worst=float(np.median(v.min(1))),
                            mean=float(np.median(v.mean(1))),profile=np.median(v,axis=0).tolist())
        d = [(c['arms'][name],c['arms']['prior']) for c in x]
        diff = [np.subtract(a['exit'],b['exit']) for a,b in d if a['exit'] and b['exit']]
        row['joint_contacts'] = len(diff)
        row['outgoing_delta'] = np.median(diff,axis=0).tolist() if diff else None
    return stats


def decision(s):
    medium = s['medium']
    return dict(legal=all(v['axis']['legal']>=v['prior']['legal'] for v in s.values()),
                stable=len(medium['axis']['robust_gains'])>=2 and
                       medium['axis']['stable']>medium['prior']['stable'],
                movement=all(v['axis']['measured'][k]<1.10*v['prior']['measured'][k]
                             for v in s.values() for k in ('turns','jerk_speed')),
                specific=all(medium['axis']['stable']>medium[k]['stable'] for k in ROLES[2:]))


def main():
    src = ROOT/'branches.json'
    trial_data = json.loads(src.read_text())
    assert all(trial.digest(k)==h for k,h in trial_data['pins'].items())
    stats = {m:assess(trial_data['rows'],m) for m in ('medium','stock')}
    gate = decision(stats)
    doc = dict(stats=stats,gate=gate,passed=all(gate.values()),cpu=trial_data['cpu']+trial.cpu(),
               pins={str(src):trial.digest(src),str(Path(__file__).resolve().relative_to(Path.cwd())):trial.digest(__file__)})
    with (ROOT/'results.json').open('x') as f:
        json.dump(doc,f,allow_nan=False)
        f.write('\n')
    for k,v in stats.items():
        for n,z in v.items():
            print(k,n,z['legal'],z['contacts'],z['stable'],z['speed']['worst'],z['measured'],z['outgoing_delta'])
    print(gate,doc['cpu'])


if __name__=='__main__':
    main()
