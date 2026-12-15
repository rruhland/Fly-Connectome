"""Score calibration inference on counterfactual repeated blocks."""
from pathlib import Path
import json
import numpy as np

from . import zero_shift as z

ROLES = ('carry','wins','faults','reactive','unchanged','informed','positive','negative')


def stream(ids,reverse=False):
    blocks = np.array_split(ids,4)
    modes = [0,2,1,0] if reverse else [0,1,2,0]
    return np.repeat(modes,list(map(len,blocks)))


def roll(d,ids,reverse,role):
    mode = stream(ids,reverse)
    state = 0
    records = []
    for i,b in zip(ids,mode,strict=True):
        if role=='informed':
            action = b
        elif role in ('carry','wins','faults'):
            action = state
        else:
            action = {'reactive':0,'unchanged':0,'positive':1,'negative':2}[role]
        estimate = z.infer(d['readings'][i,b,action])
        win = d['reactive'][i,b] if role=='reactive' else d['win'][i,b,action]
        records.append([int(action),int(estimate),int(win)])
        if role=='carry' or (role=='wins' and win) or (role=='faults' and not win):
            state = estimate
    return np.array(records)


def compare(ids,y,ref):
    return dict(gained=ids[(y==1)&(ref==0)].tolist(),lost=ids[(y==0)&(ref==1)].tolist())


def evaluate(d,ids,reverse):
    env = stream(ids,reverse)
    result = {}
    prefs = {role:roll(d,ids,reverse,role) for role in ROLES}
    for role,values in prefs.items():
        action,estimate,y = values.T
        scores = [int(block.sum()) for block in np.array_split(y,4)]
        result[role] = dict(choices=action.tolist(),estimates=estimate.tolist(),legal=y.tolist(),
                     correct_estimate=int((estimate==env).sum()),correct_start=int((action==env).sum()),
                     wins=int(y.sum()),blocks=scores,on_switch=y[1:][env[1:]!=env[:-1]].tolist(),
                     vs_unchanged=compare(ids,y,prefs['unchanged'][:,2]),
                     vs_reaction=compare(ids,y,prefs['reactive'][:,2]))
    return result


def report():
    meta = z.read(z.ROOT/'cases.json')
    assert all(z.digest(k)==v for k,v in meta['pins'].items())
    with np.load(z.DATA) as f,np.load(z.base.DATA) as old:
        d = dict(f)
        np.testing.assert_array_equal(d['win'][:,0,0],old['win'][:,0,-1])
    np.testing.assert_array_equal(np.array([z.infer(obs) for obs in d['readings'].reshape(-1,5,2)]),
                                  d['estimate'].ravel())
    panels = dict(other=np.arange(61,203),rapid=np.arange(61))
    results = {label:{name:evaluate(d,ids,rev) for name,ids in panels.items()}
               for label,rev in [('primary',False),('reverse',True)]}
    primary = results['primary']
    informed = all(primary[k]['informed']['wins']>=primary[k]['unchanged']['wins']+margin
                   for k,margin in [('other',5),('rapid',2)])
    pooled = {r:sum(panel[r]['wins'] for panel in primary.values()) for r in ROLES}
    advance = bool(informed and all(r['carry']['wins']>max(r[v]['wins'] for v in ('reactive','unchanged'))
                   and r['carry']['blocks'][-1]>=r['unchanged']['blocks'][-1] for r in primary.values())
                   and pooled['carry']>max(pooled['wins'],pooled['faults']))
    return dict(results=results,informed=informed,advance=advance,pooled=pooled,
                missing=int((~np.isfinite(d['readings']).all((-2,-1))).sum()),
                early_contacts=int((d['hit']&(d['time']*60<8)).sum()),
                trials=int(d['win'].size+d['extra'].sum()),cpu=meta['cpu'],script=z.digest(Path(__file__)))


if __name__=='__main__':
    out = report()
    (z.ROOT/'results.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print({k:v for k,v in out.items() if k!='results'})
    for label,groups in out['results'].items():
        for g,res in groups.items():
            print(label,g,[(r,v['wins'],v['correct_estimate'],v['blocks']) for r,v in res.items()])
