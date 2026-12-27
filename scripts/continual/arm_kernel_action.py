"""CL1839. Measure how much a response estimate can change in the direct actor."""
import json
from pathlib import Path

import numpy as np

from . import context_reuse_play as sessions, time_sense_fit as rates
from .context_reuse_play import base,old,src
from .repeat_land_score import pair

ROOT = Path('artifacts/cl1839_arm_kernel')
SIZE = dict(original=(8,6),varied=(6,4))
STEP = 360./4096.


def inputs():
    return [Path(__file__),ROOT/'PROTOCOL.md',Path(sessions.__file__),Path(rates.__file__),
            rates.player.FIT,pair.run.CPP,Path(base.__file__),Path(pair.__file__),*sessions.inputs()]


def read(panel,i,files):
    source = sessions.source(panel,i,'reset')
    files.append(source)
    return pair.read(source)[0]


def film(panel,i,r,constants):
    key = base.study.slot(i)
    with sessions.config(panel,i,'reset',None):
        p = old.mechanics(key,r,constants)
        e = pair.example(key,r,p,'active')
    e.update(x0=pair.fit.baseline(e),state=old.audit.initial(r)['table'])
    rates.features(e)
    return e


def proposal(a):
    states = np.repeat(a[None],3,axis=0)
    for v,target in zip(states[1:],(.18,.82)):
        x = v[:24].reshape(3,8)
        x[:,1:3] += (target-x[:,:3].sum(1))[:,None]/2.
    return states


def record(e,u,q,sim,r):
    np.testing.assert_array_equal(e['tape'],u[0])
    np.testing.assert_allclose(q[0],[t['measured'][1:4] for t in r['trace'][16:]],rtol=0,atol=1.e-8)
    pair.common.validate(e,u)
    H = sim(e['p'][0],u,e['setup'])
    n = pair.run.fit.prev.count(H,e['deadline'],45)
    assert n[0]==base.check.count(r,45)
    np.testing.assert_allclose(H[0,H[0,:,3]>0,:5],np.array(e['r']['expected']).reshape(-1,5),
                               rtol=0,atol=1.e-7)
    k = np.flatnonzero(np.any(u[1,:,1:4]!=u[2,:,1:4],axis=-1))
    time = r['trace'][16+int(k[0])]['obs']['now'] if len(k) else None
    ahead = [bool(time is not None and j<len(r['contacts']) and time<r['contacts'][j]['time'])
             for j in range(2)]
    return dict(seed=r['seed'],active=bool(e['frames']),scores=n,first=time,before=ahead)


def main():
    files = inputs()
    constants = old.archive.sim.constants()
    out,stats = {},{}
    with pair.runtime() as (play,sim):
        for panel,(count,width) in SIZE.items():
            rows = []
            for i in range(count*width):
                r = read(panel,i,files)
                e = film(panel,i,r,constants)
                u,q = play(e['p'][0],e,np.repeat(e['landing'][None],3,axis=0),proposal(e['state']))
                rows.append(record(e,u,q,sim,r))
            out[panel] = rows
            n = np.array([a['scores'] for a in rows])
            stats[panel] = dict(active=sum(a['active'] for a in rows),scores=n.sum(0),
                                change=int((n[:,1]!=n[:,2]).sum()),
                                before=np.array([a['before'] for a in rows]).sum(0))
            print(panel,stats[panel],flush=True)
    base.write(ROOT/'action.json.gz',dict(rows=out,stats=stats,pins=src.pins(files),cpu=pair.cpu()))


if __name__=='__main__':
    main()
