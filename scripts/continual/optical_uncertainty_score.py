"""CL1565. Compare routed actions on native cuts, using one horizon per cut."""
import json
from pathlib import Path
import sys
from time import process_time

import numpy as np

from . import optical_uncertainty_schedule as src
from .optical_uncertainty_schedule import archive,rule,source,cal


def development(files):
    path = cal.ROOT/'trials.json.gz'
    files.add(path)
    trials = archive.read(path)
    assert all(archive.digest(k)==v for k,v in trials['pins'].items())
    plan = src.schedules({k:archive.DATA/v for k,v in source.PANELS.items() if k!=486},files)
    for r in trials['rows']:
        d = plan[r['panel']].pop((r['game'],r['leg']))
        for k,v in d['forecasts'].items():
            np.testing.assert_array_equal(v,r['predictions'][trials['roles'].index(k)])
        assert r['first']==d['first'] and r['label']==d['label']
        yield compact(dict(r,**d),trials['roles'])
    assert not any(plan.values())


def compact(r,roles):
    idx = [roles.index(name) for name in r['routes']]
    n = min(r['steps'])
    rates = np.array(r['rates'])[idx,:n-1]
    q = np.array(r['q'])[idx,:n]
    command = abs(np.diff(rates,axis=1)).sum((1,2))
    velocity = 60*abs(np.diff(q,n=2,axis=1)).sum((1,2))
    wins = np.array(r['wins'])[:,idx]
    hit = np.array(r['hit'])[idx]
    return dict({k:r[k] for k in ('panel','game','leg','id','scores','routes','first')},
        wins=wins.tolist(),hit=hit.tolist(),command=command.tolist(),velocity=velocity.tolist(),
        error=[float(np.mean(abs(np.subtract(r['forecasts'][k],r['label'])[:3]/cal.SCALE[:3])))
               for k in r['routes']])


def summarize(rows):
    wins = np.array([r['wins'] for r in rows])
    stable = wins.all(1)
    prior = wins[:,0,0]
    first = np.array([r['first'] for r in rows])
    result = {}
    for i,role in enumerate(rule.MODES):
        first_edit = set()
        changed = []
        for r in rows:
            key = (r['panel'],r['game'])
            if r['routes'][i]!='rolling' and key not in first_edit:
                first_edit.add(key)
                changed.append(r)
        result[role] = dict(legal=wins[:,:,i].sum(0).tolist(),stable=int(stable[:,i].sum()),
            contact=sum(r['hit'][i] for r in rows),changes=sum(r['routes'][i]!='rolling' for r in rows),
            saved=int(sum(~prior&wins[:,0,i])),lost=int(sum(prior&~wins[:,0,i])),
            stable_new=int(sum(~stable[:,0]&stable[:,i])),stable_lost=int(sum(stable[:,0]&~stable[:,i])),
            first_legal=int(sum(first&wins[:,0,i])),first_edited=len(changed),
            edited_before=sum(r['wins'][0][0] for r in changed),
            edited_after=sum(r['wins'][0][i] for r in changed),
            **{k:float(np.mean([r[k][i] for r in rows])) for k in ('error','command','velocity')})
    return dict(total=len(rows),first=int(first.sum()),roles=result)


def main():
    start = process_time()
    files = {Path(__file__)}
    dev = list(development(files))
    groups = dict(development=dev)
    if '--development' not in sys.argv:
        path = rule.ROOT/'transfer.json.gz'
        files.add(path)
        data = archive.read(path)
        assert all(archive.digest(k)==v for k,v in data['pins'].items())
        groups['transfer'] = [compact(r,data['roles']) for r in data['rows']]
    rows = sorted([r for group in groups.values() for r in group],key=lambda r:(r['panel'],r['game'],r['leg']))
    groups.update({str(k):[r for r in rows if r['panel']==k] for k in sorted(set(r['panel'] for r in rows))})
    stats = {name:summarize(sorted(group,key=lambda r:(r['panel'],r['game'],r['leg'])))
             for name,group in groups.items()}
    pins = {str(p.resolve().relative_to(Path.cwd())):archive.digest(p) for p in files}
    for k,r in stats.items():
        print(k,r['total'],[(name,m['legal'][0],m['stable'],m['changes'],m['lost'],m['stable_lost'])
                            for name,m in r['roles'].items()])
    if 'transfer' in groups:
        result = dict(stats=stats,rows=rows,pins=pins,roles=rule.MODES,cpu=process_time()-start)
        (rule.ROOT/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
        print(result['cpu'],data['cpu'])


if __name__=='__main__':
    main()
