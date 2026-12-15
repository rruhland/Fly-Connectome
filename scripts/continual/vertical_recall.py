"""CL123. Does motion recall inform the vertical component of the first strike?"""
from pathlib import Path
from time import process_time
import numpy as np
from . import pose_context as p
from .pose_context import _read,_write,digest

ROOT = Path('artifacts/cl123_vertical_recall')
PLAN = ROOT/'PROTOCOL.md'
ROLES = (*p.ROLES,'reference','zero')


def segment(agent,steps):
    if agent.role=='reset':
        agent.banks[1] = p.Bank()
    if agent.role=='cold':
        agent.banks[0] = p.Bank()
    pred = []
    for obs,y in steps:
        i,z = agent.issue(obs,False)
        pred.append(z)
        if agent.role not in ('half','frozen'):
            agent.banks[i].update(obs,y)
    return np.stack(pred)


def physical(arm,start,end):
    delta = arm.pose(end.reshape(-1,5))[:,2].reshape(end.shape[:-1])-arm.pose(start)[:,2,None]
    return delta*60000


def evaluate(arm,agents,src,probes,history,i):
    steps = p.inputs(src)
    data = _read(src)
    q,ref = [np.array([h[k][:5] for h in data['history']]) for k in (0,1)]
    predictions = []
    for name,agent in agents.items():
        pred = segment(agent,steps)
        err = np.abs(pred-q[7:127]).mean(1)*1000
        np.testing.assert_allclose(err,history[name]['drops'][i]['errors'],atol=1e-10,rtol=0.)
        predictions.append(pred)
        agent.block(probes[15*i:15*(i+1)],True)
    speed = physical(arm,p.quantize(q[6:126]),np.stack(predictions,axis=1))
    desired = physical(arm,ref[6:126],ref[7:127,None])
    true = physical(arm,q[6:126],q[7:127,None])
    estimate = np.column_stack((speed,desired,np.zeros(120)))
    impact = data['proof']['impacts'][0]['start']*60
    n = int(np.ceil(impact-1.e-8))-7
    assert 0<n<120
    error = abs(estimate-true)
    return dict(tick=impact,count=n,actual=true[:n+1,0].tolist(),predicted=estimate[:n+1].tolist(),
                before=error[:n].mean(0).tolist(),last=error[n-1].tolist(),impact=error[n].tolist())


def metrics(rows,prior):
    later = np.stack([r['before'] for r in rows[1:]])
    impact = np.stack([r['impact'] for r in rows[1:]]).mean(0)
    def beats(name):
        k = ROLES.index(name)
        v = later[:,k]-later[:,0]
        ratio = .9 if name in ('reset','pooled') else 1.
        return bool(later[:,0].mean()<ratio*later[:,k].mean() and v.sum()>v.max())
    ok = all(beats(k) for k in ('reset','pooled','reference','zero'))
    pooled = np.array(prior['pooled']['early'])
    pose = np.array(prior['pose']['early'])
    delta = pooled-pose
    ratio = pose.mean()/pooled.mean()
    strict = ratio<.9 and delta.sum()>delta[1:].max()
    return dict(before=later.mean(0).tolist(),impact=impact.tolist(),
                last=np.mean([r['last'] for r in rows[1:]],axis=0).tolist(),
                strict_first5=bool(strict),pose_to_pooled=float(ratio),
                advance=bool(ok and impact[0]<=1.1*impact[ROLES.index('reset')]),rows=rows)


def report():
    from scripts.experimental import tt1065_rotary_transfer as optics
    start = process_time()
    meta = p.ROOT/'results.json'
    saved = _read(meta)
    assert all(digest(k)==h for k,h in saved['pins'].items())
    files = {Path(__file__),PLAN,meta,Path(optics.__file__),optics.MODEL}
    arm = optics.Arm()
    training,probes = p.table_samples()
    results = {}
    for key in ('shift','twist'):
        agents = {k:p.Agent(k,training) for k in p.ROLES}
        history = saved['panels'][key]['roles']
        rows = []
        for i in range(4):
            src = p.drop.DROPS/f'shift-{i}-ramp.json.gz' if key=='shift' else p.other.ROOT/f'{i}-carry.json.gz'
            files.add(src)
            rows.append(evaluate(arm,agents,src,probes,history,i))
        results[key] = metrics(rows,history)
    return dict(panels=results,advance=all(x['advance'] for x in results.values()),roles=list(ROLES),
                cpu=process_time()-start,pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    print(ROLES,d['advance'],d['cpu'])
    for k,v in d['panels'].items():
        print(k,v['advance'],v['strict_first5'],v['pose_to_pooled'])
        for j in ('before','last','impact'):
            print(j,np.round(v[j],2))
