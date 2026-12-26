"""CL1603. Replay the same commands and exchange actuator memories at retrieval."""
import gzip
import json
from copy import deepcopy
from pathlib import Path

import numpy as np

from . import response_revisit as mem
from .response_revisit import prev, ref, src, law, fork, STEP, audit

ROOT = Path('artifacts/cl1603_revisit_credit')
CONTROLS = ('address','pooled','local','delete')
STORED = ('first','middle','early','late','last_only')


def encoder(p,a):
    return STEP*np.floor(audit.archive.measured(p,a)[-1,1:4]/STEP+.5)


def observe(session,j,p,a,start):
    if j==4 and session.mode=='delete':
        session.bank = [(idx,w) for idx,w in session.bank if idx>=2]
    session.begin()
    if start is not None:
        q = STEP*np.floor(audit.archive.measured(p,a)/STEP+.5)
        for i in range(start,len(a)):
            session.read(q[i,1:4])
            session.accept(STEP*(a[i,1:4]-a[i-1,1:4]))
    return session.finish(j)


def choose(mode,bank,body,j):
    if mode in CONTROLS:
        return body
    if (mode=='early' and j>=6) or (mode=='late' and j<6):
        return body
    if mode=='last_only':
        selected = bank[-1:]
    elif mode.startswith('individual'):
        selected = [bank[int(mode.split('_')[1])]]
    else:
        selected = [(k,w) for k,w in bank if (k<2)==(mode!='middle')]
    assert selected
    return np.mean([w.reshape(3,8)[:,:3].sum(1) for k,w in selected],axis=0)


def act(e,z,w,p,mode,history):
    session = deepcopy(history['address'])
    if mode=='delete':
        session.bank = [(j,x) for j,x in session.bank if j>=2]
    if mode=='local':
        session.bank = []
    session.begin()
    a = e['tape'].copy()
    o,start,end = e['origin'],e['r']['start'],e['stop']
    u = v = np.zeros(3)
    if start is not None:
        for i in range(start,end):
            t = z['trace'][16+i]
            body = session.read(encoder(p,a[:i]))
            b = choose(mode,session.bank,body,i-start)
            d = prev.command(t,w,u,v,o,b)
            assert abs(v-d).max()<=(4 if t['choice']['period'] is not None else 7)
            v,u = d,u+d
            session.accept(STEP*v)
            a[i,1:4] = o+u
        a[end:,1:4] = o+u
        assert abs(a).max()<=34 and abs(a[:,1:4]-o).max()<=34
        assert abs(np.diff(a,axis=0)).max()<=8
    return a


def test(sim,e,z,w,p,history,original):
    a = history['address']
    modes = ['address','local','delete',*STORED]+['individual_'+str(i) for i in range(len(a.bank))]
    actions = np.stack([act(e,z,w,p,m,history) for m in modes])
    np.testing.assert_array_equal(actions[0,:,1:4],original['commands'])
    settings = law.calibration(e['panel'],p[109],2.,0.)
    y = sim(p,actions,settings)
    np.testing.assert_allclose(y[0,y[0,:,3]>0,:5],np.array(original['contacts']).reshape(-1,5),rtol=0,atol=1.e-8)
    power = mem.fit.prev.count(y,e['deadline'])
    assert power[0]==original['hits']
    out = {}
    for i,m in enumerate(modes):
        indices = np.flatnonzero((actions[i]!=actions[0]).any(1))
        start = e['r']['start']
        edit = int(indices[0]-start) if len(indices) else None
        if m=='late':
            assert edit is None or edit>=6
        out[m] = dict(edit=edit,hits=int(power[i]),contacts=y[i,y[i,:,3]>0,:5].tolist(),
                    commands=actions[i,:,1:4].astype(int).tolist())
    return out


def main():
    raw = mem.ROOT/'results.json.gz'
    previous = json.loads(gzip.decompress(raw.read_bytes()))
    files = [Path(k) for k in previous['pins'] if ':' not in k]
    assert all(previous['pins'][k]==v for k,v in src.pins(files).items())
    files += [raw,ROOT/'PROTOCOL.md',Path(__file__)]
    w = np.array(json.loads((mem.TRAIN/'fit.json').read_bytes())['models']['free']['w'])
    it = iter(previous['rows'])
    rows = []
    with law.runtime(fork) as sim:
        for panel,batch in mem.dataset(files):
            for layout in mem.ARMS:
                history = {m:mem.Memory(m) for m in CONTROLS}
                for j,(e,z) in enumerate(batch):
                    record = next(it)
                    assert (z['seed'],panel,list(layout))==(record['seed'],record['panel'],record['layout'])
                    r = e['r']
                    p = mem.exchange(r['params']) if record['arm'] else np.array(r['params'])
                    x = record['table']['address']
                    actions = test(sim,e,z,w,p,history,x) if j>=4 else None
                    a = e['tape'].copy()
                    a[:,1:4] = x['commands']
                    log = {m:observe(h,j,p,a,r['start']) for m,h in history.items()}
                    np.testing.assert_allclose(log['address']['errors'],x['errors'],rtol=0,atol=1.e-10)
                    for m in ('local','delete'):
                        if j>=4 and record['active']:
                            assert actions[m]['commands'][:r['start']]==x['commands'][:r['start']]
                    rows.append(dict(panel=panel,layout=layout,seed=r['seed'],group=r['group'],offer=j,
                                   actions=actions,log=log,active=record['active'],start=r['start']))
    assert next(it,None) is None
    final = [r for r in rows if r['offer']>=4]
    for m in CONTROLS:
        a = [r['log'][m]['errors'] for r in final if r['active']]
        print(m,np.concatenate(a).mean(),np.concatenate([x[:6] for x in a]).mean())
    for m in ('address','local','delete',*STORED):
        z = [r['actions'][m] for r in final]
        print(m,sum(x['hits'] for x in z),sum(x['edit'] is not None for x in z))
    print('best',sum(max(y['hits'] for y in r['actions'].values()) for r in final))
    with (ROOT/'results.json.gz').open('xb') as f:
        f.write(gzip.compress(json.dumps(dict(rows=rows,pins=src.pins(files),cpu=ref.job.cpu()),
            allow_nan=False).encode(),mtime=0))


if __name__=='__main__':
    main()
