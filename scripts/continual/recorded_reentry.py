"""CL1716. Does an unlabeled motion memory work across recorded and simulated arms?"""
import gzip
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import predictive_switch_trials as past, servo_state as servo, plant_switch as simulation
from . import arm_profile
from .predictive_switch_trials import model, source, Router, STEP
from .arm_profile import logs

ROOT = Path('artifacts/cl1716_recorded_reentry')


def streams(files,raw):
    recordings = list(logs.read(StringIO(raw)))
    assert [int(k) for k,_ in recordings]==list(range(41,59))
    table = [[] for _ in range(4)]
    for meta,du,q,_,_ in past.stream():
        if meta['task']=='table':
            table[meta['group']].append(((meta['id'],meta['leg']),du,q))
    for g,(lo,hi) in enumerate([(0,5),(5,10),(10,14),(14,18)]):
        for j,(key,du,q) in enumerate(table[g]):
            yield g,'table',j,key,du,q
        path = simulation.path(g,'prior')
        files.append(path)
        for j,r in enumerate(json.loads(gzip.decompress(path.read_bytes()))[:-1]):
            active = [t for t in r['trace'] if t['started']]
            q = np.array([t['encoder'] for t in active])
            u = np.array([r['prefix']['origin'][1:4]]+[t['issued'][1:4] for t in active[:-1]])
            yield g,'bounce',j,r['seed'],np.diff(u,axis=0),q
        for j,(key,tape) in enumerate(recordings[lo:hi]):
            q = np.array([t[2] for t in tape])
            u = np.array([t[1] for t in tape])
            yield g,'desk',j,key,np.diff(np.vstack([np.zeros(3),u[:-1]]),axis=0),q


def nonlinear(observer,writes,q):
    observer.reset()
    error = []
    for i in range(len(q)):
        if i:
            error.append(float(abs(delta-q[i]+q[i-1]).mean()/STEP))
        delta = observer.tick(writes[i],q[i])['adaptive']
    return error


def replay(files,raw):
    prior = source.initial()
    desk = servo.Body(json.loads(arm_profile.PRIOR.read_bytes())['broad'])
    full,short,table,bounce = Router(prior),Router(prior,1),Router(prior),Router(prior)
    separate = {k:Router(prior) for k in ('table','desk','bounce')}
    physical = {key:np.array([t[1] for t in tape]) for key,tape in logs.read(StringIO(raw))}
    single = {}
    records = []
    for g,kind,index,key,du,q in streams(files,raw):
        err = past.baseline(prior,single,du,q,kind,g)
        if not index:
            err['masked'] = full.movement(du,q,masked=True)['error']
        result = full.movement(du,q)
        err['full'] = result['error']
        err['recent'] = short.movement(du,q)['error']
        err['own'] = separate[kind].movement(du,q)['error']
        for k,r in [('table',table),('bounce',bounce)]:
            if kind in (k,'desk'):
                v = r.movement(du,q)['error']
                if kind=='desk':
                    err[k+'_desk'] = v
        if kind=='desk':
            err['nonlinear'] = nonlinear(desk,physical[key],q)
        records.append(dict(group=g,kind=kind,index=index,key=key,errors=err,keys=result['keys'],
                   selected=result['selected'],final=result['prob'][-1]))
    return records


def summary(rows):
    out = {}
    for k in sorted(set.intersection(*(set(r['errors']) for r in rows))):
        x = [r['errors'][k] for r in rows]
        out[k] = [float(np.mean([np.mean(y[:n]) for y in x])) for n in (1,5,None)]
    return out


def main():
    t = process_time()
    files = [ROOT/'PROTOCOL.md',source.PRIOR,past.data.TRIALS,past.data.OLD,Path(__file__),
             *(Path(m.__file__) for m in (past,past.data,model,simulation,source,arm_profile,logs,servo)),
             *source.SOURCE,Path(servo.__file__).with_name('feedback_motion.py'),
             Path(servo.__file__).with_name('cross_axis.py'),ROOT.parent/'cl1313_servo_state/results.json']
    reference = files[-1]
    raw = logs.recorded()
    rows = replay(files,raw)
    assert len(rows)==270
    data = {}
    for k in ['table','bounce','desk']:
        series = [r for r in rows if r['kind']==k]
        data[k] = dict(all=summary(series),switch=summary([r for r in series if not r['index']]),
                back=summary([r for r in series if r['group'] and not r['index']]))
    series = [r for r in rows if r['kind']=='desk']
    late = [r for r in series if int(r['key'])>=51]
    check = json.loads(reference.read_bytes())['results']['desk']['scores']['adaptive']['all']['mae']
    mae = float(np.mean([x for r in late for x in r['errors']['nonlinear']])*STEP)
    assert abs(mae-check)<1.e-9,(mae,check)
    data['desk'].update(late=summary(late),omitted=[summary([r for r in series if r['group']!=g]) for g in range(4)])
    print('desk',data['desk']['all'],mae)
    with (ROOT/'results.json.gz').open('xb') as f:
        info = dict(records=rows,summary=data,reference=mae,pins=simulation.src.pins(files),
                   git={logs.SOURCE:sha256(raw.encode()).hexdigest()},cpu=process_time()-t)
        f.write(gzip.compress(json.dumps(info,allow_nan=False).encode(),mtime=0))


if __name__=='__main__':
    main()
