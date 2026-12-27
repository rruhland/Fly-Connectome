"""CL1815. Measure the value of reusing a past movement's error on another release."""
import json
from pathlib import Path

import numpy as np

from .rate_message_score import base, study, motor, old, pair, player, src

ROOT = Path('artifacts/cl1815_message_cross')
CHANNELS = ('rebound','first','second','motion')


def read(i):
    r, = pair.read(study.path(i,'base'))
    return dict(key=motor.key(*study.prepared(r)),error=motor.summarize(r['trace'],r['detections']),
                setup=base.study.identity(i),material=r['level'])


def earlier(i,rows):
    options = [j for j in range(i//6*6,i) if rows[j]['error'].any()]
    current = rows[i]
    similar = [j for j in options if current['setup']==rows[j]['setup']]
    distances = {j:np.linalg.norm(rows[j]['key']-current['key']) for j in options}
    return dict(near=min(reversed(options),key=distances.get,default=None),
                last=options[-1] if options else None,known=similar[-1] if similar else None)


def contrast(i,rows,mean):
    ids = earlier(i,rows)
    z = np.zeros(4)
    inputs = dict(reset=z,constant=mean if ids['last'] is not None else z)
    for k,v in ids.items():
        m = z if v is None else rows[v]['error']
        inputs[k] = m
        if k=='last':
            continue
        inputs.update({f'{k}_{name}':w*m for name,w in (('flip',-1),('half',.5),('double',2))})
        for col,name in enumerate(CHANNELS):
            d = m*np.eye(4)[col]
            inputs[f'{k}_only_{name}'] = d
            inputs[f'{k}_omit_{name}'] = m-d
    return ids,inputs


def measure(i,rows,constants,ref,w,mean,play,sim):
    r, = pair.read(study.path(i,'base'))
    state = old.audit.initial(r)['table']
    p = base.mechanics(i,r,constants)
    with base.config(i,'active',base.folder(i)):
        e = pair.example(base.study.slot(i),r,p,'active')
    x = pair.fit.baseline(e)
    law = np.asarray(json.loads(player.FIT.read_bytes())['w'])[None]
    y = player.fit.apply(e,x,player.fit.basis(e),player.fit.projection(e['frames']),law)[0]
    ids,inputs = contrast(i,rows,mean)
    shift = np.stack([*inputs.values(),*[s['error'] for s in rows]])@w.T
    features = motor.apply(y,motor.basis(e['frames']),shift)
    u,q = play(p,e,features,np.repeat(state[None],len(shift),axis=0),detail=True)
    base.checkup.common.validate(e,u)
    np.testing.assert_array_equal(u[0],e['tape'])
    np.testing.assert_allclose(q[0,:,:3],[t['measured'][1:4] for t in r['trace'][16:]],atol=1.e-8,rtol=0)
    n,h = base.checkup.common.grade(sim,e,u)
    np.testing.assert_array_equal(n[:,0],ref['phases'])
    np.testing.assert_array_equal(h[:,0],ref['high_phases'])
    changed = np.any(u!=u[:1],axis=(1,2))
    v = np.stack([n[6],n.min(0),h[6],h.min(0),changed],axis=1)
    return dict(i=i,ids=ids,policy=dict(zip(inputs,v)),matrix=v[len(inputs):])


def metrics(a):
    return dict(zip(('powers','floor','high','strong','changes','gain','loss'),a.tolist()))


def delta(a,b):
    d = a[:,0]-b[0]
    return np.column_stack([a,d.clip(min=0),(-d).clip(min=0)])


def contrasts(data):
    keys = list(data[0]['policy'])
    a = np.array([delta(np.array(list(row['policy'].values())),row['policy']['reset'])
                  for row in data])
    return dict(zip(keys,map(metrics,a.sum(axis=0)),strict=True))


def relation(i,j,rows):
    x,y = rows[i],rows[j]
    if i==j:
        return 'self'
    if x['setup']==y['setup']:
        return 'same'
    if x['material']==y['material']:
        return 'material'
    if (x['material']<.7)==(y['material']<.7):
        return 'range'
    return 'other'

def crossed(data,rows):
    groups = {}
    for i,row in enumerate(data):
        a = delta(row['matrix'],row['policy']['reset'])
        for j,source in enumerate(data):
            powered = source['policy']['reset'][0]
            labels = [relation(i,j,rows)]
            if i!=j:
                labels.append('fail' if not powered else 'single' if powered==1 else 'multiple')
            for name in labels:
                groups.setdefault(name,{}).setdefault(i,[]).append(a[j])
    out = {}
    for k,g in groups.items():
        x = np.array([np.mean(v,axis=0) for v in g.values()])
        out[k] = dict(targets=len(x),sources=sum(map(len,g.values())),**metrics(x.sum(0)))
    return out


def predictive(data,rows,mean):
    out = {}
    for k,indices in [('repeat',(1,2,4)),('change',(3,)),('restore',(5,)),('after',(1,2,3,4,5))]:
        estimates = {}
        for i,row in enumerate(data):
            if i%6 not in indices:
                continue
            ids,inputs = contrast(i,rows,mean)
            for name in ('constant','near','last','known','reset'):
                estimates.setdefault(name,[]).append(abs(inputs[name]-rows[i]['error']))
        correct = {}
        for role in ('near','last','known'):
            correct[role] = sum(r['ids'][role] is not None and
                                rows[r['ids'][role]]['setup']==rows[r['i']]['setup']
                                for r in data if r['i']%6 in indices)
        out[k] = dict(same=correct,mae={name:np.mean(a,axis=0) for name,a in estimates.items()})
    return out


def main():
    files = [ROOT/'PROTOCOL.md',Path(__file__),*study.inputs(),Path(pair.__file__),
             Path(old.__file__),Path(base.checkup.common.__file__)]
    w,mean = study.load()
    refs = []
    for g in range(8):
        p = base.ROOT/f'check-{g}.json.gz'
        o = pair.read(p)
        assert src.pins(list(map(Path,o['pins'])))==o['pins']
        refs.extend(o['rows'])
        files.append(p)
    assert [r['i'] for r in refs]==list(range(48))
    files.extend(study.path(i,'base') for i in range(48))
    rows = list(map(read,range(48)))
    constants = old.archive.sim.constants()
    with pair.runtime() as (play,sim):
        data = [measure(i,rows,constants,r['active'],w,mean,play,sim) for i,r in enumerate(refs)]
    out = dict(inputs=rows,data=data,contrasts=contrasts(data),cross=crossed(data,rows),
               prediction=predictive(data,rows,mean),pins=src.pins(files),cpu=pair.cpu())
    base.write(ROOT/'results.json.gz',out)


if __name__=='__main__':
    main()
