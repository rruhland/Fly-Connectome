"""CL1252. Compare three-read travel given the same executed commands."""
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
from time import process_time

import numpy as np
from . import arm_cycle_score as study,cross_axis,opening_replay
from .arm_cycle_score import ROLES,run,setup_match,readings

ROOT = Path('artifacts/cl1252_changed_travel')
KEYS = ('102','201','210','reference','mean','021','wrong')


def associate(rows,bank,method):
    current = setup_match.evaluate(*readings(rows[0]['warm']),bank)['expanded']
    p = np.array([float(k==current) for k in KEYS])
    yield current
    for r in rows[1:]:
        u,q = readings(r['prefix']['prep'])
        u -= r['idle'][-1]['issued'][1:4]
        e = np.array([setup_match.errors(u,q,bank[k]).mean() for k in KEYS])
        score = np.exp(-20*(e-e.min())/cross_axis.STEP)
        if method=='recall':
            score *= .8*p+.2/len(p)
        p = score/score.sum()
        if method in ('fresh','recall') and u.any():
            current = KEYS[p.argmax()]
        yield current


def taps(u):
    du = np.diff(u,axis=0,prepend=np.zeros((1,3)))
    return np.lib.stride_tricks.sliding_window_view(np.pad(du,((8,0),(0,0))),8,axis=0)[:,:,::-1]


def replay(rows,bank,cov,method):
    models = {k:cross_axis.Response(dict(mean=w.ravel(),P=cov),'ordinary') for k,w in bank.items()}
    ordered = [r['warm']+r['idle']+r['prefix']['prep']+r['trace'] for r in rows]
    u = np.array([t['issued'][1:4] for block in ordered for t in block])
    x = taps(u)
    i = 0
    last = None
    for r,k,block in zip(rows,associate(rows,bank,method),ordered,strict=True):
        model = models[k]
        check = r['role']==method
        if check:
            assert k==(r['trace'][0]['association']['used'] if r['offer'] else r['association']['best'])
        start = len(block)-len(r['trace'])
        errors = []
        for j,t in enumerate(block):
            q = np.array(t['encoder'] if j>=start else t['encoder'][1:4])
            if last is not None and (method!='startup' or (not r['offer'] and j<start)):
                model.update(x[i],q-last)
            if j>=start and t['readout'] and j+3<len(block):
                w = model.w.reshape(3,8)
                if check:
                    np.testing.assert_allclose(w,t['readout']['weights'],rtol=0,atol=1.e-9)
                pred = (x[i+1:i+4].sum(axis=0)*w).sum(axis=1)
                errors.append(pred-(block[j+3]['encoder']-q))
            last = q
            i += 1
        if errors and r['offer']<8:
            yield dict(offer=r['offer'],source=r['role'],method=method,chosen=k,n=len(errors),
                       joint=float(np.abs(errors).mean()),lift=float(abs(errors@opening_replay.LEVER).mean()))


def score(rows):
    def average(k,field,items):
        return mean(r[field] for r in items if r['method']==k)
    gains = {}
    metrics = {}
    for field in ['joint','lift']:
        def gain(items):
            return average('single',field,items)-average('recall',field,items)
        room = [gain([r for r in rows if r['room']==g]) for g in range(4)]
        changes = {k:gain([r for r in rows if r['source']==k]) for k in ROLES}
        gains[field] = dict(room=room,sources=changes,outside=float(sum(room)-max(room))/3)
        metrics[field] = {k:average(k,field,rows) for k in ROLES}
    return dict(offers=len(rows)//4,windows=sum(r['n'] for r in rows)//4,gains=gains,**metrics)


def held(rows,alt):
    # Separate disturbance and response drift on the same held requests.
    gains = json.loads(study.GAINS.read_text())['gain']
    u = np.array([t['issued'][1:4] for r in rows
                  for t in r['warm']+r['idle']+r['prefix']['prep']+r['trace']])
    step = cross_axis.STEP
    a,b = [study.curve(u,v,gains) for v in (alt,not alt)]
    for j in (3,6):
        r = rows[j]
        i = 110+145*j
        x = np.array([t['measured'] for t in r['idle']+r['prefix']['prep'][:1]])
        t = np.arange(11)[:,None]/10
        y = a[i:i+11]+(b[i:i+11]-a[i:i+11])*t*t*(3-2*t)
        z = x.copy()
        z[:,1:4] += step*(np.round(a[i:i+11]/step)-np.round(y/step))
        yield dict(source=r['role'],seed=r['seed'],offer=j,
                   actual=float(abs(np.diff(x,axis=0)).sum()),fixed=float(abs(np.diff(z,axis=0)).sum()))
        a,b = b,a


def main():
    start = process_time()
    state = study.original.panel.continuous.study.corrected.STATE
    table = json.loads(state.read_text())['broad']
    bank = study.matrices(table)
    data,holds = [],[]
    for g in range(4):
        history = study.sim.play.read(run.path(g))
        for k in ROLES:
            rows = [r for r in history if r['role']==k]
            holds.extend(held(rows,run.alternate(g)))
            for method in ROLES:
                data.extend(dict(t,room=g) for t in replay(rows,bank,table['P'],method))
    result = {k:score([r for r in data if r['offer'] in indices])
              for k,indices in dict(original=[0,1,2],changed=[3,4,5],restored=[6,7],all=range(8)).items()}
    parent = run.ROOT/'results.json'
    files = {Path(__file__),Path(cross_axis.__file__),Path(opening_replay.__file__),
             Path(setup_match.__file__),ROOT/'PROTOCOL.md',state,parent,*map(Path,json.loads(parent.read_text())['pins'])}
    d = dict(rows=data,holds=holds,stats=result,cpu=process_time()-start,
             pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(d,allow_nan=False)+'\n')
    for k,s in result.items():
        print(k,s['joint'],s['lift'])
    print(d['cpu'])


if __name__=='__main__':
    main()
