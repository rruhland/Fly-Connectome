"""CL1367. Compare earlier optical learning to a current-flight decision alone."""
import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import process_time
import numpy as np

from . import surface_motor as study, residual_motion_score as replay
from .surface_motor import ROOT,pressure,parent

MODES = (*study.NAMES,'carry','reset','opposite','prior','assisted','smooth')


def select(prior,updated,level):
    remembered = int(prior>=.64)
    reverse = 1-remembered if prior!=.55 else 0
    start = [0,1,2,remembered,0,reverse,remembered,int(level>=.64),3]
    later = start.copy()
    if updated is not None:
        later[3:6] = [int(updated>=.64)]*3
    return start,later


def actions(r,w,prior):
    p = np.asarray(r['params'])
    o = p[111:114]
    a = np.asarray(r['response'])
    if a.ndim==2:
        a = a[:,:3].sum(axis=1)
    lo,hi = np.maximum(-34,-34-o),np.minimum(34,34-o)
    tape = r['commands'][0]
    out = np.broadcast_to(tape,(len(MODES),len(tape),5)).copy()
    u = np.zeros((len(MODES),3))
    v = u.copy()
    update = r['update']
    mode,later = select(prior,update[2] if update else None,r['level'])
    timing,ratio = r['time'],.55
    for j in range(r.get('lock',0),r['length']):
        if update and j==update[0]:
            _,timing,ratio = update
            mode = later
        h = timing-j
        if h< -10:
            break
        d = parent.prior.change(w[mode],h,ratio,r['incoming'],a,o,u,v)
        y = np.clip(u+d,lo,hi)
        out[:,j,1:4] = y+o
        v,u = y-u,y
    out[:,j+int(h>=-10):,1:4] = (u+o)[:,None]
    return out


def score(test,r,w,prior):
    p = np.array(r['params'])
    u = actions(r,w,prior)
    for j,i in enumerate([0,1,2,-1]):
        original = parent.prior.act(r,w[j:j+1],.55,r['time'],r['update'])[0]
        np.testing.assert_array_equal(u[i],original)
    if r['offer']==0:
        assert prior==.55
        np.testing.assert_array_equal(u[3:6],np.broadcast_to(u[3],u[3:6].shape))
    v = np.diff(u,axis=1,prepend=np.broadcast_to(p[110:115],(len(u),1,5)))
    assert abs(v).max()<=8 and abs(u-p[110:115]).max()<=34 and abs(u).max()<=34
    row = dict(seed=r['seed'],level=r['level'],offer=r['offer'],prior=prior,update=r['update'],
               rough=(np.diff(v[:,:21,1:4],axis=1)**2).mean(axis=(1,2)).tolist())
    for k,s in [('normal',0.),('limited',1.)]:
        hit = test(p,pressure.internal(u,p[111],s))
        runs = np.cumprod((hit[:,1:4,0]>.05)&(hit[:,1:4,1]>=.045),axis=1).sum(axis=1)
        row[k] = runs.tolist()
    return row


def summarize(rows):
    stats = dict(n=len(rows),rough=np.mean([r['rough'] for r in rows],axis=0).tolist())
    for k in ('normal','limited','robust'):
        win = np.array([r[k] if k!='robust' else np.minimum(r['normal'],r['limited']) for r in rows])
        stats[k] = dict(total=win.sum(axis=0).tolist(),pairs=(win>=2).sum(axis=0).tolist(),
                        triples=(win>=3).sum(axis=0).tolist(),gain=np.maximum(win[:,3:4]-win,0).sum(axis=0).tolist(),
                        loss=np.maximum(win-win[:,3:4],0).sum(axis=0).tolist())
    return stats


def main():
    start = process_time()
    ref = pressure.ROOT/'results.json'
    old = json.loads(ref.read_text())
    model = json.loads(study.MODEL.read_text())
    files = {Path(__file__),study.MODEL,ref,*map(Path,model['pins']),*map(Path,old['pins'])}
    w = np.array([v['w'] for v in model['models'].values()]+[json.loads(pressure.MODEL.read_text())['models']['smooth']['w']])
    priors = {}
    for _,folder in replay.PANELS.values():
        for g in range(4):
            with gzip.open(ROOT.parent/folder/f'part-{g}.json.gz') as f:
                for r in json.load(f):
                    if r['role']=='online' and r['offer']<8:
                        first = next((t['opening'] for t in r['trace'] if t['started']),None)
                        if first:
                            priors[r['seed']] = first['ratio']
    rows,groups = [],{k:[] for k in replay.PANELS}
    with replay.newer.fork.runtime() as test:
        for name,r,_ in replay.packets(files):
            assert r['seed'] not in model['training']
            row = score(test,r,w,priors[r['seed']])
            earlier = old['groups'][name][len(groups[name])]
            assert row['seed']==earlier['seed'] and all(row[k][-1]==earlier[k]['runs'][-1] for k in ('normal','limited'))
            rows.append(row)
            groups[name].append(row)
    stats = {}
    print(MODES)
    for name,group in dict(groups,all=rows,weak=[r for r in rows if r['level']<.64],
            lively=[r for r in rows if r['level']>=.64],first=[r for r in rows if not r['offer']],
            switch=[r for r in rows if r['offer'] in (2,5)]).items():
        s = stats[name] = summarize(group)
        print(name,s['normal']['total'],s['normal']['pairs'],s['robust']['total'])
    d = dict(stats=stats,groups=groups,modes=MODES,cpu=process_time()-start,
             pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(d,allow_nan=False)+'\n')
    print(d['cpu'])


if __name__=='__main__':
    main()
