"""CL1057. Reissue different skill motions on the same native joints."""
from pathlib import Path
from time import process_time
import os
import sys

import numpy as np

from . import group_transfer as panel
from .group_transfer import job,cuts,worker,digest
from .joint_recall import trial,engine,GRID,base

ROOT = Path('artifacts/cl1057_body_crossover')
PITCH = slice(1,4)
ROLES = ('bounce','table','other_bounce','other_table','current','frozen','plain')
K = 6


def strength(slot):
    return 1.+np.array([0.,.28,-.24,.32,0.])*np.array([
        [1,1,1,1,1],[1,-1,1,-1,1],[1,-1,-1,-1,1],[1,1,-1,1,1]])[slot]


def tape(case):
    _,p,t,*_ = case
    u = np.zeros((trial.H,5))
    recorded = np.array(p['actions'][t:t+trial.H])[:,:5]
    u[:len(recorded)] = recorded
    return u


def lessons(case,slot,limits,files):
    path = ROOT.parent/'cl1052_blade_sessions'/f'part-{slot}.json.gz'
    files.add(path)
    reference = tape(case)
    reference[:,[0,4]] = 0.
    for r in worker._read(path)[:10]:
        assert r['role']=='nearest'
        delta = np.diff([t['issued'][PITCH] for t in r['trace']],axis=0)
        moving, = np.where(np.any(delta!=0.,axis=1))
        if len(moving):
            active = delta[moving[0]:][:trial.H//2]
            bounce = np.zeros_like(reference)
            bounce[:2*len(active):2,PITCH] = np.deg2rad(active)/limits[0,PITCH]
            return dict(bounce=bounce,table=reference),r['seed']
    raise ValueError('No movement')


class Estimate:
    def __init__(self,limits,ref,prior=None):
        self.stride,self.lo,self.hi = limits[:,:5]
        self.refs = np.tile(ref[:5],(len(GRID),1))
        self.last = None
        broad = np.tile(base.prior()[:,None],(1,5))
        self.prob = broad if prior is None else .9*prior+.1*broad

    def observe(self,q):
        z = base.encoder(q)
        if self.last is not None:
            v = np.clip(self.refs-self.last,-.045,.045)
            resid = (z-self.last-v)/.006
            self.prob /= 1.+resid**2
            self.prob /= self.prob.sum(0)
        self.last = z

    def write(self,u):
        delta = self.stride*np.clip(GRID[:,None]*u,-.8,.8)
        self.refs = np.clip(self.refs+delta,self.lo,self.hi)


def learn(limits,ref,q,commands):
    reader = Estimate(limits,ref)
    reader.prob[:] = 1./len(GRID)
    for z,u in zip(q,commands,strict=True):
        reader.observe(z)
        reader.write(u)
    return reader.prob


class Control:
    def __init__(self,role,limits,ref,commands,bank):
        self.role = role
        self.target = np.array(ref[:5])
        self.brain = Estimate(limits,self.target,bank.get('bounce' if role=='frozen' else role))
        self.commands = commands
        self.log = []

    def step(self,t,q):
        intended = self.commands[t]
        if t<K:
            return intended
        b = self.brain
        if self.role not in ('plain','frozen'):
            b.observe(q)
        gain = GRID[b.prob.argmax(0)]
        center = np.sum(b.refs*b.prob,axis=0)
        u = intended.copy()
        if self.role!='plain':
            u[PITCH] = np.clip(((self.target-center)/b.stride+u)[PITCH]/gain[PITCH],-.8,.8)
        self.target = np.clip(self.target+b.stride*intended,b.lo,b.hi)
        b.write(u)
        self.log.append([u.tolist(),gain[PITCH].tolist()])
        return u


def harness(control,gain):
    def apply(t,q,unused):
        u = control.step(t,q)
        return u if t<K else np.clip(u*gain,-.8,.8)
    return apply


def run(slot):
    from scripts.experimental import tt1432_long_cut as long,tt2310_rapid_practice as t
    core = sorted(os.sched_getaffinity(0))[slot]
    os.sched_setaffinity(0,{core})
    start = process_time()
    files = {ROOT/'PROTOCOL.md',long.C.L.F.CPP,Path(__file__),panel.ROOT/'results.json'}
    files.update(Path(m.__file__) for m in (panel,trial,cuts,worker,job,base,engine,engine.access,engine.native,
                                         t,t.A,long,long.C,long.C.B,long.C.L.F,long.P.cache,long.P.E))
    arena,hand,sim,stock,guard = engine.access.setup(t,core,np.zeros(3))
    limits = hand.limits
    def issue(s,policies):
        assert not s['received'] and not s['latch']
        args = (np.zeros_like(hand.actor.gain),s['q'],s['prev'],s['ref'],limits[0])
        cut = long.P.cache._Cut(s['state'],False,args)
        return trial.evaluate(long,sim,arena,cut,policies)
    rows = []
    gain = strength(slot)
    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(arena):
            source = next(case for case in cuts.cases(slot,files) if case[3]==0)
            demos,seed = lessons(source,slot,limits,files)
            ref = source[0]['ref'][:5]
            keys = ROLES[:4]
            moves = [demos[k.removeprefix('other_')] for k in keys]
            actions = [np.clip((2.-gain if 'other' in k else gain)*u,-.8,.8) for k,u in zip(keys,moves)]
            _,_,q,steps = issue(source[0],[lambda i,*args,a=a:a[i] for a in actions])
            n = min(steps)
            bank = {k:learn(limits,ref,z[:n],u[:n]) for k,z,u in zip(keys,q,moves,strict=True)}
            evidence = dict(ref=ref.tolist(),n=n,q=q[:,:n].tolist(),seed=seed,
                            commands=np.array(moves)[:,:n].tolist(),profiles={k:a.tolist() for k,a in bank.items()})
            print('source',slot,n,[GRID[x.argmax(0)][PITCH] for x in bank.values()],flush=True)
            for practice,i,case in panel.cases(slot,files):
                if practice:
                    continue
                s,p,tick,j,r,_ = case
                cmd = tape(case)
                initial = p['obs'][tick+K][3]
                actors = [Control(k,limits,initial,cmd,bank) for k in ROLES]
                out,u,q,steps = issue(s,[harness(c,gain) for c in actors])
                assert min(steps)>K+3
                np.testing.assert_array_equal(q[:,:K+1],np.broadcast_to(q[0,:K+1],q[:,:K+1].shape))
                side = engine.half_table.outcome(out['legal'],out['landing'])
                rows.append(dict(id=p['card']['id'],index=i,leg=j,ref=initial,steps=steps,
                    side=side.tolist(),u=u.tolist(),q=q.tolist(),logs=[a.log for a in actors]))
    finally:
        arena.close()
        stock.close()
    worker._write(ROOT/f'case-{slot}.json.gz',dict(rows=rows,evidence=evidence,cpu=process_time()-start,
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))
    print(slot,len(rows),flush=True)


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    run(int(sys.argv[1]))
