"""CL626. A past successful movement and a relative sighting at a later encounter."""
from pathlib import Path
from time import process_time,perf_counter_ns
from unittest.mock import patch
import sys
import os
import numpy as np
from scripts.experimental import tt1065_rotary_transfer as body
from . import shifted_vision as prior
from .shifted_vision import cuts,digest,worker,teacher
from .edge_teacher import engine

ROOT = Path('artifacts/cl626_visual_reuse')
ROLES = ('memory','translated','reverse','unconstrained','scramble')


def offset(arm,q,shift,role):
    jac = arm.tangent(q)
    if role=='scramble':
        jac = np.roll(jac,1,axis=1)
    b = jac[:3]
    matrix = b.T@b+.04**2*np.eye(5)
    if role!='unconstrained':
        matrix += .20**2*(jac[3:].T@jac[3:])
    amount = -shift if role=='reverse' else shift
    return np.linalg.solve(matrix,b[2]*amount)


class Replay:
    def __init__(self,arm,limits,ref,remembered,role):
        self.arm,self.role = arm,role
        self.stride,self.lo,self.hi = limits[:,:5]
        self.target = np.array(ref[:5])
        self.issued = self.target.copy()
        self.baseline = remembered
        self.shift = None

    def step(self,u,reading=None):
        self.target = np.clip(self.target+u*self.stride,self.lo,self.hi)
        if reading is not None:
            assert self.shift is None
            self.shift = reading-self.baseline
        if not self.shift or self.role=='memory':
            self.issued = self.target.copy()
            return u
        delta = offset(self.arm,self.target,self.shift,self.role)
        goal = np.clip(self.target+delta,self.lo,self.hi)
        cmd = np.clip((goal-self.issued)/self.stride,-.8,.8)
        self.issued = np.clip(self.issued+self.stride*cmd,self.lo,self.hi)
        return cmd


def commands(arm,limits,ref,u,base,seq):
    signal = prior.read(seq)
    assert signal is not None
    t = signal['read']
    assert signal==prior.read(seq[:t+1])
    proposals,times = [],[]
    for role in ROLES:
        policy = Replay(arm,limits,ref,base,role)
        rates = []
        for i,v in enumerate(u):
            start = perf_counter_ns()
            rates.append(policy.step(v,signal['height'] if t==i else None))
            elapsed = perf_counter_ns()-start
            if role=='translated' and i>=t:
                times.append(elapsed)
        proposals.append(rates)
    batch = np.stack(proposals)
    assert np.max(abs(batch))<=.8 and np.all(batch[:,:t]==u[:t])
    return batch,signal,times


def sources(slot,files):
    for case in cuts.cases(slot,files):
        s,p,t,j,r,h = case
        uid = p['card']['id']
        if uid not in prior.IDS or j!=p['offers']-1:
            continue
        path = prior.ROOT/f'case-{prior.IDS.index(uid)}.json.gz'
        files.add(path)
        data = worker._read(path)
        assert all(digest(k)==v for k,v in data['pins'].items())
        _,cue,trained = prior.source(uid,files)
        assert data['id']==uid and t==cue
        base = prior.read(data['rows'][0]['seq'])['height']
        u = np.array(trained['commands'])
        for dz,item in zip(teacher.CHECKS,data['rows'],strict=True):
            assert item['dz']==dz
            yield case,u,base,item


def run(slot):
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long
    core = sorted(os.sched_getaffinity(0))[slot]
    os.sched_setaffinity(0,{core})
    start = process_time()
    advance = engine.native.advance
    files = {ROOT/'PROTOCOL.md',Path(__file__),long.C.L.F.CPP,body.MODEL}
    files.update(Path(o.__file__) for o in (prior,prior.timing,prior.timing.cam,prior.prior,body,teacher,
        engine,worker,cuts,cuts.recorder,cuts.revise,cuts.live,engine.access,engine.access.stand,
        engine.native,advance,advance.a,t,t.A,long,long.C,long.C.B,long.C.L.F,long.P.cache,long.P.E))
    arm = body.Arm()
    a,hand,sim,stock,guard = engine.access.setup(t,core,np.zeros(3))
    rows = []
    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(a),patch.object(advance,'LEAD',14):
            for (s,p,tick,j,r,h),u,base,item in sources(slot,files):
                dz = item['dz']
                engine.access.relocate(a,s,hand,long,np.zeros(3))
                assert not guard.violations(a.data,update=False) and not s['received'] and not s['latch']
                batch,signal,times = commands(arm,hand.limits,h['ref'],u,base,item['seq'])
                args = (np.zeros_like(hand.actor.gain),s['q'],s['prev'],s['ref'],hand.limits[0])
                cut = long.P.cache._Cut(s['state'],False,args)
                with engine.native.source.surface(a,sim,engine.LEVELS['regular']):
                    out,pre = advance.extended(a,sim,cut if not dz else t.A.shifted(a,cut,dz),False,batch)
                ap = out['approach']
                hits = ap[:,18]==1
                assert hits[0] and out['legal'][0]==item['paid']
                assert min(ap[hits,0]*60)>signal['read']
                n = min(46,signal['read']+1)
                np.testing.assert_array_equal(out['rates'][:,:n],batch[:,:n])
                radius = np.linalg.norm(pre[:,:3]-ap[:,4:7],axis=1)
                rows.append(dict(id=p['card']['id'],dz=dz,tick=signal['read'],shift=signal['height']-base,
                    u=batch.tolist(),elapsed=times,legal=out['legal'].tolist(),hit=hits.tolist(),
                    radius=np.where(hits,radius,-1).tolist(),normal=np.where(hits[:,None],ap[:,7:10],0.).tolist()))
                print(slot,p['card']['id'],dz,rows[-1]['legal'],flush=True)
    finally:
        a.close()
        stock.close()
    worker._write(ROOT/f'case-{slot}.json.gz',dict(rows=rows,cpu=process_time()-start,
        pins={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files}))


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    run(int(sys.argv[1]))
