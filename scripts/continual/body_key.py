"""CL108. Change the learned key and the executing body independently."""
from pathlib import Path
import os
import sys
from time import process_time
from unittest.mock import patch
import numpy as np
from . import body_key_capture as capture,switched_access as trial
from .body_key_capture import ROOT,PLAN,cap,_read,_write,digest

LEAD = np.array([2.,2.4,2.4,2.,1.6])


def stroke(F,tick,bank,amount):
    q,eta = F.Q.K.predict(tick['x'],bank)
    key = F.W.M.key(tick,bank['center'])
    model = {k:bank['motor_'+k] for k in ('base','x','coef')}
    z = F.Q.L.infer(key,model)[0]
    sim = F.Q.L.kernel(key[None],model['x']).max()
    return q-amount*np.eye(5)[4],eta,z,sim


def goals(pose,z):
    sign = 1. if pose[0]>0 else -1.
    center = pose+z[:5]*[sign*.095,.055,.055,.125,sign*.16]
    center[1:3] += .065
    rate = np.clip(np.array([.046,.059,.059,.055,-.02])+z[5:]*[.032,.034,.034,.04,.035],
                   -.069,.069)*[sign,1.,1.,1.,sign]
    return center,rate


def delay(ref,limits,center,rate,eta,windup=5.,lead=LEAD):
    stride,lo,hi = limits[:,:5]
    first = np.clip(center-windup*rate,lo,hi)
    diff = ref-first
    late = abs(diff)/(.8*stride)-(np.asarray(eta)[...,None]-windup-lead)
    need = np.where(diff*rate>0,np.maximum(0.,late),0.)
    return (rate**2*need).sum(-1)/np.maximum(1.e-12,(rate**2).sum(-1))


def records(slot,files):
    def rows(root,src):
        path = root/f'cuts-0-{slot}.json'
        files.add(path)
        assert all(digest(k)==h for k,h in _read(path)['pins'].items())
        with np.load(path.with_suffix('.npz')) as f:
            d = dict(f)
        for n,key in enumerate(d['index']):
            panel,case,i,j,k,offset = key
            if offset or k!=1:
                continue
            assert panel==0 and case==slot and j==0
            g = _read(src(0,slot,i))
            p = g['points'][j]
            w = p['windows'][k]
            yield key,p,w,g['impulse']['choices'][1],d,n
    for a,b in zip(rows(cap.ROOT,cap.source),rows(ROOT,capture.source),strict=True):
        np.testing.assert_array_equal(a[0],b[0])
        assert a[2]['ticks'][0]['x']==b[2]['ticks'][0]['x'] and a[3]==b[3]
        yield a,b


def run(slot,core):
    from scripts.experimental import tt2310_rapid_practice as s,tt1432_long_cut as long,tt2054_live_policy as F
    start = process_time()
    files = {PLAN,Path(__file__),F.BANK,capture.live.ROOT/'results.json'}
    files.update(Path(m.__file__) for m in (capture,cap,trial,trial.early.b.stand,s.A,long,s.C,F,F.Q.K,F.Q.T,F.Q.L,F.W.M))
    with np.load(F.BANK) as f:
        bank = dict(f)
    setup = s.L.setup
    with cap.scene(0,slot),patch.object(s.L,'setup',lambda _:setup(core)):
        arena,m,sim,stock = trial.early.b.stand.setup(s)
    for model in (arena.model,sim.model):
        cap.old.fixed.base.old.base.check(model,cap.angle(0,slot)/.06)
    rows = []
    with s.L.P.S.C.NEAR.local.partner.enabled([]),s.L.P.T.course(arena):
        for both in records(slot,files):
            ticks = [{k:np.asarray(v) for k,v in item[2]['ticks'][0].items()} for item in both]
            strokes = [stroke(F,tick,bank,both[0][3]) for tick in ticks]
            np.testing.assert_array_equal(strokes[0][0],strokes[1][0])
            assert strokes[0][1]==strokes[1][1]
            for i,(idx,p,w,amount,d,n) in enumerate(both):
                np.testing.assert_array_equal(m.limits,d['limits'])
                cut = long.P.cache._Cut(d['state'][n],bool(d['received'][n]),long.D.args(w,m,0))
                ref = ticks[i]['ref'][:5]
                u = np.stack([F.Q.T.motion(ref,m.limits,q,eta,z)[0] for q,eta,z,_ in strokes])
                count = min(32,len(w['ticks']))
                np.testing.assert_allclose(u[i,:count],np.asarray(p['actions'][w['t']:w['t']+count])[:,:5],atol=1.e-10,rtol=0.)
                out = trial.measure(s,arena,sim,cut,bool(d['latch'][n]),u)
                delivery = p['placements']['delivered'][1]
                assert out['survived'][i,4]==p['credit'][1]['legal']
                assert (out['approach'][i,18]==1)==bool(delivery.get('near_contact'))
                for j,(q,eta,z,similarity) in enumerate(strokes):
                    target,rate = goals(q,z)
                    t = min(int(eta),len(w['ticks'])-1)
                    packet = w['ticks'][t]
                    lag = np.subtract(packet['ref'][:5],packet['q'][:5])
                    rows.append(dict(index=idx[:5],body=i,key=j,t=t,eta=eta,depth=-delivery['near_bounce']['ball'][1],
                                pose=q,center=target,rate=rate,z=z,similarity=similarity,ref=ref,lag=lag,
                                late=delay(ref,m.limits,target,rate,eta),**{k:v[j] for k,v in out.items()}))
    dest = ROOT/f'swap-{slot}.npz'
    np.savez_compressed(dest,**{k:np.stack([r[k] for r in rows]) for k in rows[0]})
    files.add(dest)
    _write(dest.with_suffix('.json'),dict(cpu=process_time()-start,
           pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))
    arena.close()
    stock.close()


if __name__=='__main__':
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2310_rapid_practice,tt1432_long_cut,tt2054_live_policy
    import multiprocessing as mp
    assert len(os.listdir('/proc/self/task'))==1
    with mp.get_context('fork').Pool(4,maxtasksperchild=1) as pool:
        pool.starmap(run,enumerate(sorted(os.sched_getaffinity(0))[:4]),chunksize=1)
