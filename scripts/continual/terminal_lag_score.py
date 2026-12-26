"""CL1597. Test direct lag compensation and distinguish paired wins from common failures."""
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import drive_swap_score as previous, terminal_lag as model
from .drive_swap_score import archive
from .terminal_lag import ROOT,ROLES


def compact(row):
    entry = previous.compact(row)
    clock = 60*row['f'][2]
    ref = np.asarray(row['ref'])
    target = np.array(row['codes'][0])
    q = np.asarray(row['q'])[:,:min(row['steps'])]
    samples = [model.response.sample(target,clock,actual,ref) for actual in q]
    if any(s is None for s in samples):
        error = None
    else:
        residual = np.array(samples)[:,:,2:]
        residual[:,:,1] *= 60.
        error = np.linalg.norm(residual,axis=1).tolist()
    return dict(entry,f=row['f'],error=error)


def summarize(rows):
    wins = np.array([r['wins'] for r in rows])
    hits = np.array([r['hit'] for r in rows])
    nominal = wins[:,0]
    stable = wins.all(1)
    old,safe = nominal[:,0],stable[:,0]
    error = np.array([r['error'] for r in rows if r['error'] is not None])
    times = np.array([r['ms'] for r in rows])
    roles = {}
    for i,name in enumerate(ROLES):
        won,all_three = nominal[:,i],stable[:,i]
        roles[name] = dict(legal=wins[:,:,i].sum(0).tolist(),hit=int(sum(hits[:,i])),
           saved=int(sum(won&~old)),lost=int(sum(~won&old)),stable=int(sum(all_three)),
           stable_new=int(sum(~safe&all_three)),stable_lost=int(sum(safe&~all_three)),
           stable_saved=int(sum(~old&all_three)),changed=sum(r['first'][i] is not None for r in rows),
           mean_error=error[:,i].mean(0).tolist(),median_error=np.median(error[:,i],axis=0).tolist(),
           **{k:float(np.mean([r[k][i] for r in rows])) for k in ('command','joint','travel','turns')})
    return dict(n=len(rows),measured=len(error),roles=roles,faults=int(sum(~old)),
        any_save=int(sum(~old&nominal[:,1:4].any(1))),any_stable=int(sum(~old&stable[:,1:4].any(1))),
        all_miss=int(sum(~hits[:,:4].any(1))),common_fault=int(sum(~nominal[:,:4].any(1))),
        common_win=int(sum(nominal[:,:4].all(1))),
        strict=int(sum(~wins[:,:,0].any(1)&stable[:,1:4].any(1))),
        ms=np.percentile(times,[50,99,100]).tolist(),late=int(sum(times>1000/60)))


def choices(practice,transfer):
    """No test outcome reaches selection. Rotations preserve assignment within each arm."""
    x = np.array([r['f'] for r in practice])
    y = np.array([r['wins'][0][:4] for r in practice],float)
    rotated = np.roll(y,len(y)//2,axis=0)
    roles = ('original','paired','fixed','frequency','rotated','one_sided')
    result = {k:[] for k in roles}
    for r in transfer:
        delta = (x-r['f'])/model.motor.SCALE
        w = np.exp(-.5*np.sum(delta**2,axis=1))
        def winner(outcome,weight):
            return int((weight@(outcome-outcome[:,:1])/(1+weight.sum())).argmax())
        available = np.arange(len(w))[:,None]%4==np.arange(4)
        partial = (.5+w@(y*available))/(1.+w@available)
        selected = (0,winner(y,w),int(y.sum(0).argmax()),winner(y,np.ones_like(w)),
                    winner(rotated,w),int(partial.argmax()))
        for k,action in zip(roles,selected,strict=True):
            result[k].append(action)
    return result


def transfer_report(practice,transfer):
    selected = choices(practice,transfer)
    old = np.asarray([r['wins'] for r in transfer])[:,:,0]
    report = {}
    for name,actions in selected.items():
        w = np.array([[t[a] for t in r['wins']] for a,r in zip(actions,transfer,strict=True)])
        report[name] = dict(actions=actions,changed=sum(a!=0 for a in actions),
            nominal=int(sum(w[:,0])),stable=int(sum(w.all(1))),
            saved=int(sum(~old[:,0]&w[:,0])),lost=int(sum(old[:,0]&~w[:,0])),
            stable_lost=int(sum(old.all(1)&~w.all(1))))
    return report


def run():
    start = process_time()
    path = ROOT/'trials.json.gz'
    trials = archive.read(path)
    assert all(archive.digest(k)==v for k,v in trials['pins'].items())
    assert tuple(trials['roles'])==ROLES
    rows = list(map(compact,trials['rows']))
    by_panel = {k:[r for r in rows if r['panel']==k] for k in (914,1102)}
    assert list(map(len,by_panel.values()))==[101,109]
    assert {r['id'] for r in by_panel[914]}.isdisjoint(r['id'] for r in by_panel[1102])
    stats = {str(k):summarize(group) for k,group in by_panel.items()}
    stats['all'] = summarize(rows)
    early = stats['914']
    transfer = None
    if early['any_save']>=2 and early['any_stable']>=1:
        transfer = transfer_report(by_panel[914],by_panel[1102])
    files = (path,Path(__file__),Path(archive.__file__),Path(model.__file__),Path(previous.__file__))
    pins = {str(p.resolve().relative_to(Path.cwd())):archive.digest(p) for p in files}
    out = dict(rows=rows,stats=stats,pins=pins,transfer=transfer,practice=len(trials['samples']),
               cpu=process_time()-start,native_cpu=trials['cpu'])
    print({k:(m['any_save'],m['any_stable'],m['measured']) for k,m in stats.items()})
    print(out['practice'],out['native_cpu'],out['cpu'],bool(transfer))
    (ROOT/'results.json').write_text(json.dumps(out,separators=(',',':'),allow_nan=False)+'\n')


if __name__=='__main__':
    run()
