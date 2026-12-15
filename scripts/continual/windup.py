"""CL109. Learn an early preparation target from ordinary camera observations."""
import os
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch
import numpy as np
from . import body_key as key,advance as early
from .body_key import cap,trial,_read,_write,digest

ROOT = Path('artifacts/cl109_windup')
PLAN = ROOT/'PROTOCOL.md'
ROLES = ('ordinary','immediate','frozen','carry','cold','wins','faults')
LEAD = early.LEAD
WIDTH = 12


def cue(pre):
    for i,t in enumerate(pre):
        x = t['x']
        if x is not None and x[4]<-.85 and (x[1]+.45)/(-x[4])<=.15:
            return len(pre)-i
    return 0


def windup(F,x,bank,amount,limits):
    q,_ = F.Q.K.predict(np.asarray(x),bank)
    center,rate = key.goals(q-amount*np.eye(5)[4],bank['motor_base'])
    return np.clip(center-5.*rate,*limits[1:,:5])


def features(x,raw):
    a,b,c,v,w,u = x
    side = 1. if a+v*(-1.53-b)/w<0 else -1.
    fold = np.array([side,1.,1.,1.,side])
    return np.r_[1.,side*a/.3,b/.25,(c-1.2)/.3,side*v,(w+4.)/1.2,u/2.,raw*fold],fold


class Forecast:
    def __init__(self):
        self.a = np.tile(np.eye(WIDTH),(len(ROLES),1,1))
        self.b = np.zeros((len(ROLES),WIDTH,5))
        self.n = np.zeros(len(ROLES),int)

    def predict(self,x,raw,fold,limits):
        return np.clip(raw+(x@np.linalg.solve(self.a,self.b))*fold,*limits[1:,:5])

    def observe(self,x,residual,win,practice):
        for i,role in enumerate(ROLES):
            if role in ('ordinary','immediate') or role==('cold' if practice else 'frozen'):
                continue
            if role=='wins' and not win[i] or role=='faults' and win[i]:
                continue
            self.a[i] += np.outer(x,x)
            self.b[i] += np.outer(x,residual)
            self.n[i] += 1


def learn(F,bank,limits,files):
    memory = Forecast()
    ids = []
    for panel in range(2):
        for slot in range(4):
            for i in range(4):
                path = trial.cap.source(panel,slot,i)
                files.add(path)
                g = _read(path)
                amounts = iter(g['impulse']['choices'])
                for p in g['points']:
                    for k,w in enumerate(p['windows']):
                        amount = next(amounts)
                        if not k:
                            continue
                        lead = cue(w['pre'])
                        assert 0<lead<=LEAD
                        packet = w['pre'][-lead]['x']
                        raw = windup(F,packet,bank,amount,limits)
                        x,fold = features(packet,raw)
                        actual = windup(F,w['ticks'][0]['x'],bank,amount,limits)
                        memory.observe(x,fold*(actual-raw),[p['credit'][k]['legal']]*len(ROLES),True)
                        ids.append(p['card']['id'])
                assert next(amounts,None) is None
    assert len(ids)==42
    return memory,ids


def prefix(existing,lead,ref,goals,stride):
    u = np.tile(existing,(len(goals),1,1))
    now = np.broadcast_to(np.asarray(ref[:5]),goals.shape).copy()
    for j in range(len(existing)-lead,len(existing)):
        u[1:,j] = np.clip((goals[1:]-now[1:])/stride[:5],-.8,.8)
        now += stride[:5]*u[:,j]
    return u


def measure(arena,sim,c,latch,u):
    native = sim.trajectories
    state = []
    def observe(*args,**kwargs):
        result = native(*args,**kwargs)
        tr = kwargs['traces']
        state.append(np.c_[tr[:,LEAD,6:11],tr[:,LEAD-1,11:16]])
        return result
    with patch.object(sim,'trajectories',observe):
        score = early.extended(arena,sim,c,latch,u)[0]
    assert len(state)==1 and np.isfinite(state[0]).all()
    return score,state[0]


def cases(panel,slot,files):
    if panel==2:
        for d,n,p,w,amount in cap.records(1,slot,files):
            yield d,n,p,w,amount
    else:
        for both in key.records(slot,files):
            idx,p,w,amount,d,n = both[panel]
            np.testing.assert_array_equal(d['index'][n-1],np.r_[idx[:5],-LEAD])
            yield d,n-1,p,w,amount


def run(panel,slot,core):
    from scripts.experimental import tt2310_rapid_practice as s,tt1432_long_cut as long,tt2054_live_policy as F
    start = process_time()
    files = {PLAN,Path(__file__),F.BANK}
    files.update(Path(m.__file__) for m in (cap,trial,trial.cap,early,key,key.capture,s.A,long,s.C,F,F.Q.K,F.Q.T,F.Q.L,F.W.M))
    with np.load(F.BANK) as f:
        bank = dict(f)
    setup = s.L.setup
    side = int(panel==2)
    with cap.scene(side,slot),patch.object(s.L,'setup',lambda _:setup(core)):
        a,m,sim,stock = trial.early.b.stand.setup(s)
    for model in (a.model,sim.model):
        cap.old.fixed.base.old.base.check(model,cap.angle(side,slot)/.06)
    limits = m.limits
    if slot:
        last = ROOT/f'trial-{panel}-{slot-1}.json'
        files.add(last)
        meta = _read(last)
        assert all(digest(k)==h for k,h in meta['pins'].items())
        ids = meta['prior']
        memory = Forecast()
        with np.load(last.with_suffix('.npz')) as f:
            memory.a,memory.b,memory.n = f['a'],f['b'],f['n']
    else:
        memory,ids = learn(F,bank,limits,files)
    rows = []
    with s.L.P.S.C.NEAR.local.partner.enabled([]),s.L.P.T.course(a),patch.object(trial,'extended',early.extended):
        for d,n,p,w,amount in cases(panel,slot,files):
            index = d['index'][n,:5]
            assert p['card']['id'] not in ids
            c = long.P.cache._Cut(d['state'][n],bool(d['received'][n]),long.D.args(w,m,-LEAD))
            latch = bool(d['latch'][n])
            lead = cue(w['pre'])
            assert 0<lead<=LEAD
            packet = w['pre'][-lead]
            raw = windup(F,packet['x'],bank,amount,limits)
            x,fold = features(packet['x'],raw)
            targets = memory.predict(x,raw,fold,limits)
            old = np.asarray(p['actions'][w['t']-LEAD:w['t']])[:,:5]
            u = np.zeros((len(ROLES),LEAD+32,5))
            u[:,:LEAD] = prefix(old,lead,packet['ref'],targets,limits[0])
            _,state = measure(a,sim,c,latch,u)
            first = w['ticks'][0]
            np.testing.assert_allclose(state[0],np.r_[first['q'][:5],first['ref'][:5]],atol=1.e-9,rtol=0.)
            for j,v in enumerate(state):
                tick = dict(x=np.asarray(first['x']),q=v[:5],ref=v[5:])
                u[j,LEAD:] = cap.old.fixed.base.motion(F,tick,limits,bank,amount)
            count = min(32,len(w['ticks']))
            np.testing.assert_allclose(u[0,LEAD:LEAD+count],np.asarray(p['actions'][w['t']:w['t']+count])[:,:5],atol=1.e-9,rtol=0.)
            assert abs(u).max()<=.8+1.e-10
            out,final = measure(a,sim,c,latch,u)
            np.testing.assert_array_equal(final,state)
            result = trial.measure(s,a,sim,c,latch,u)
            paid = result['survived'][:,4]
            np.testing.assert_array_equal(out['legal'],paid)
            assert paid[0]==p['credit'][index[-1]]['legal']
            actual = windup(F,first['x'],bank,amount,limits)
            rows.append(dict(index=index,launch=p['card']['id'],lead=lead,raw=raw,pred=targets,truth=actual,
                             x=x,fold=fold,state=state,counts=memory.n.copy(),u=u,
                             survived=result['survived'],tested=result['tested'],touch=result['approach'][:,18]==1))
            memory.observe(x,(actual-raw)*fold,paid,False)
    dest = ROOT/f'trial-{panel}-{slot}.npz'
    np.savez_compressed(dest,a=memory.a,b=memory.b,n=memory.n,limits=limits,
                        **{k:np.stack([r[k] for r in rows]) for k in rows[0]})
    files.add(dest)
    _write(dest.with_suffix('.json'),dict(cpu=process_time()-start,prior=ids,
           pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))
    print(panel,slot,len(rows),np.sum([r['survived'][:,4] for r in rows],axis=0),flush=True)
    a.close()
    stock.close()


if __name__=='__main__':
    sys.setrecursionlimit(5000)
    import multiprocessing as mp
    from scripts.experimental import tt2310_rapid_practice,tt1432_long_cut,tt2054_live_policy
    assert len(os.listdir('/proc/self/task'))==1
    cores = sorted(os.sched_getaffinity(0))
    for slot in range(4):
        tasks = [(p,slot,cores[p%len(cores)]) for p in range(3) if not (ROOT/f'trial-{p}-{slot}.json').exists()]
        if tasks:
            with mp.get_context('fork').Pool(len(tasks),maxtasksperchild=1) as pool:
                pool.starmap(run,tasks,chunksize=1)
