"""CL903. One-exchange public prediction on recorded and simulated motion."""
from copy import deepcopy
import json
from pathlib import Path
from time import process_time
import numpy as np

from . import feedback_state as learn, desk_play_fit as desk, ready_response as run
from .ready_response import audit, verify

ROOT=Path('artifacts/cl903_feedback_state')
STEP=verify.TICK
Model=learn.Model


def calibration(lag,sign):
    tr=run.move(lag,sign)['trace']
    return tuple(np.round(np.array([r[k][1:4] for r in tr])/STEP)*STEP for k in ('measured','issued'))


def banks(practice):
    state=Model()
    fir=Model(False)
    for q,u in practice:
        state.train(q,u)
        fir.train(q,u)
    return dict(carry=state, command=fir, locked=deepcopy(state), rotated=deepcopy(state).rotate(),
                cold=Model(), reset=Model(), command_cold=Model(False))


def predict(q,u,models):
    for name,m in models.items():
        if name=='reset':
            models[name]=Model()
        else:
            m.begin()
    out={k:np.stack([m.step(x,y,k!='locked') for x,y in zip(q,u,strict=True)])[:-1]
         for k,m in models.items()}
    out.update(repeat=np.diff(q,axis=0,prepend=q[:1])[:-1],still=np.zeros_like(q[:-1]))
    return out


def evaluate(uid,q,u,models):
    y=np.diff(q,axis=0)
    pred=predict(q,u,models)
    held=np.all(np.diff(u,axis=0,prepend=0.)[:-1]==0,axis=1)
    masks={'all':np.ones(len(y),bool),'holds':held,'opening':np.arange(len(y))<5}
    metrics={}
    for group,mask in masks.items():
        if not mask.any():
            continue
        results={}
        for k,p in pred.items():
            err=abs(y[mask]-p[mask])
            results[k]=dict(mae=float(err.mean()),axis=err.mean(axis=0).tolist())
        metrics[group]=dict(n=int(mask.sum()),results=results)
    return dict(uid=uid,metrics=metrics,observed=y.tolist(),held=held.tolist(),
                forecasts={k:p.tolist() for k,p in pred.items()})


def summarize(rows):
    out={}
    for group in ('all','holds','opening'):
        valid=[r['metrics'][group] for r in rows if group in r['metrics']]
        if not valid:
            continue
        out[group]={k:float(np.mean([v['results'][k]['mae'] for v in valid]))
                    for k in valid[0]['results']}
    return out


def grade(rows):
    avg=summarize(rows)
    improvements={}
    for k in ('locked','rotated','cold','reset'):
        diff=[]
        for r in rows[1:]:
            a=r['metrics']['all']['results']
            diff.append(a[k]['mae']-a['carry']['mae'])
        improvements[k]=dict(gains=sum(d>0 for d in diff),losses=sum(d<0 for d in diff),
                             mean=float(np.mean(diff)),trim=float((sum(diff)-max(diff))/(len(diff)-1)))
    return dict(summary=avg,improvements=improvements,
                representation=avg['all']['carry']<=.90*avg['all']['command'] and
                avg['holds']['carry']<=avg['holds']['command'],
                continued=all(v['trim']>0 for v in improvements.values()))


def recorded():
    tape,digest=desk.read()
    pairs=[(r.q*STEP,r.u*STEP) for r in tape]
    options={'previous':banks(pairs[:10]),'simulated':banks([calibration(0,0)])}
    result={}
    for key,models in options.items():
        rows=[evaluate(r.index,q,u,models) for r,(q,u) in zip(tape[10:],pairs[10:],strict=True)]
        result[key]=dict(grade(rows),rows=rows)
    return result,digest


def simulated(files):
    result=[]
    for g in range(4):
        cases=audit.load(run.path(g),files)['rows']
        for row in cases:
            if row['role']!='cold' or row['level'] is None:
                continue
            tr=[t for t in row['trace'] if t['started']]
            if not tr:
                result.append(dict(uid=row['seed'],lag=g%2,miss=True))
                continue
            q=np.round(np.array([t['measured'][1:4] for t in tr])/STEP)*STEP
            u=np.array([t['issued'][1:4] for t in tr])-row['prefix']['origin'][1:4]
            data=evaluate(row['seed'],q-q[0],u,banks([calibration(g%2,row['sign'])]))
            result.append(dict(data,lag=g%2,miss=False))
    return dict(rows=result,summary={str(i):summarize([r for r in result if r['lag']==i and not r['miss']])
                                    for i in (0,1)})


def main():
    files={Path(m.__file__) for m in (learn,desk,desk.base,run)}
    files.update((ROOT/'PROTOCOL.md',Path(__file__),run.SCRIPT,run.job.SCRIPT))
    start=process_time()
    real,digest=recorded()
    sim=simulated(files)
    for k,d in real.items():
        print(k,d['representation'],d['continued'],d['improvements'])
        for s,values in d['summary'].items():
            print(s,{a:round(v,4) for a,v in values.items()})
    for k,d in sim['summary'].items():
        print('sim',k,{a:round(v,4) for a,v in d['all'].items()})
    result=dict(real=real,sim=sim,source=desk.base.PUBLIC,digest=digest,cpu=process_time()-start,
                pins={str(p.resolve().relative_to(Path.cwd())):audit.digest(p) for p in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
