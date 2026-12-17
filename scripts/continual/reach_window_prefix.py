"""CL402. Branch after the arm earns credit, then simulate the actual rival stroke."""
import copy
from pathlib import Path
from unittest.mock import patch
import numpy as np
from . import reach_window as teacher
from .reach_window_capture import ROOT,digest,_read

class Checkpoint:
    def __init__(self,a):
        self.a = a
        self.data = copy.copy(a.data)
        self.attributes = []
        for obj,skip in [(a,{'model','data','partner'}),(a.partner,{'arena','atlas','impact','flight','advance'})]:
            values = {k:v for k,v in vars(obj).items() if k not in skip}
            self.attributes.append((obj,copy.deepcopy(values)))

    def restore(self):
        import mujoco
        mujoco.mj_copyData(self.a.data,self.a.model,self.data)
        for obj,d in self.attributes:
            vars(obj).update(copy.deepcopy(d))


def rollout(files,entries):
    from scripts.experimental import tt1188_switch_witness as w,tt2260_low_after_high as far,tt1432_long_cut as long
    from scripts.experimental import tt29_arm_clearance as clearance
    old = teacher.phase.old
    files.update(Path(m.__file__) for m in (w,w.N,w.W,far,long,long.P.cache,long.P.V,clearance,old,old.stand))
    plan = w.G.S.C.NEAR.source.PLAN
    files.update((Path(__file__),plan,ROOT/'AMENDMENT.md'))
    with (old.stand.arena_context(),w.G.S.C.speed.fast_court(),w.W.court(_read(plan)['ready']) as (a,_),
          patch.object(w.N,'S',far),w.N.course(a),w.G.S.C.NEAR.local.partner.enabled([])):
        old.study.game.cap.opening.geometry(a.model,'stock')
        a.max_steps = 1000000
        guard = clearance.ArmClearance(a.model)
        for s,p,t,j,m,moves,original in entries:
            a.launch(p['shot'],card=p['card'])
            a.partner.reset(seed=p['card']['seed'])
            def step(u):
                _,_,done,limit,_ = a.exchange(u,w.W.motor.MP.FAR_COMMAND)
                assert not done and not limit
            for u in p['actions'][:t]:
                step(np.array(u))
            np.testing.assert_array_equal(a.joints,s['q'])
            assert a._received_bounce and s['received'] and p['obs'][t][0]
            cp = Checkpoint(a)
            k = m['first']
            prefixes,indices = np.unique(moves[:,:k],axis=0,return_inverse=True)
            results = []
            for seq in prefixes:
                cp.restore()
                blocked = []
                for i,cmd in enumerate(seq):
                    prev = a.joints.copy()
                    step(np.r_[cmd,0.])
                    for left,right,gap in guard.violations(a.data,update=False):
                        blocked.append([i+1,str(left),str(right),float(gap)])
                assert not a._received_bounce and a._last_hitter==-1
                hit = old.event(a.events,'contact',-1,j)
                same = w.digest_json(hit)==w.digest_json(old.event(p['events'],'contact',-1,j))
                if not same:
                    print('Changed rival contact',m['id'],hit,old.event(p['events'],'contact',-1,j),flush=True)
                ref = a.data.ctrl[a._arm_ids[1][2]].copy()
                cut = long.P.cache._Cut.capture(a,())
                results.append((dict(state=cut.state,received=cut.received,q=a.joints.copy(),prev=prev,ref=ref,
                     same=same,latch=long.P.V.table_contact(a.events,t+k)),blocked))
            assert results[indices.ravel()[original]][0]['same']
            np.testing.assert_array_equal(results[indices.ravel()[original]][0]['q'][:5],p['obs'][t+k][2])
            yield indices.ravel(),results
