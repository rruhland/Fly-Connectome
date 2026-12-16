"""CL311. Alternative commands from the same earlier factual observations."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import os
import sys
import numpy as np
from . import optical_servo as live, range_trials as native, half_table
from .optical_servo import ROOT,policy,motor,digest,_read,_write

ROLES = ('online','reset','half','full','drive','first','last','passive','wins','faults')


class Replay:
    def __init__(self,arm):
        self.agent = live.Player(arm)
        self.mem = {k:policy.Stream(k) for k in ('first','last','wins','faults')}

    def issue(self,r):
        a = self.agent
        sign = r['sign']
        h = r['h']
        assert r['prior']==a.memory.memory.n and r['track'][0]==h['x']
        a.cue(h,sign)
        np.testing.assert_array_equal(a.theta,r['theta'])
        f,d = a.f,a.d
        rates = []
        preset = np.array([-.10,.08])
        for role in ROLES:
            adjusted,theta = a.memory.read(f,d)
            if role in self.mem:
                adjusted,theta = self.mem[role].read(f,d)
            if role in ('reset','half','full','drive'):
                theta = preset*dict(reset=0.,half=.5,full=1.,drive=1.)[role]
                adjusted = f if role=='drive' else f+d@theta
            goal = policy.request(a.bank,a.arm,h,f,adjusted,theta,
                                  'passive' if role=='passive' else 'empirical',sign)
            rates.append(policy.movement(a.bank,*goal,h['ref']))
        obs = r['reads']
        stride,lo,hi = a.bank.limits[:,:5]
        current = np.array(h['ref'][:5])
        for i,((q,ref),x,u) in enumerate(zip(obs,r['track'],r['u'],strict=True)):
            np.testing.assert_allclose(current,ref[:5],atol=1.e-12,rtol=0.)
            np.testing.assert_array_equal(a.command(x,np.array(q),np.array(ref)),u)
            np.testing.assert_array_equal(rates[0][i] if i<46 else np.zeros(5),u)
            current = np.clip(current+stride*u,lo,hi)
        assert r['won']==any(e['kind']=='legal_return' and e['side']==1 for e in r['events'])
        contact = next((e for e in r['events'] if e['kind']=='contact' and e['side']==1),None)
        assert bool(contact)==r['hit']
        label = motor.cam.measurement(r['track'])
        if label is not None:
            assert not contact or label[0]+r['cue']<60*contact['time']
            for m in self.mem.values():
                m.write(f,d,label[1],r['won'])
        return np.stack(rates)


def run(slot):
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long,tt1065_rotary_transfer as bodymap
    sys.setrecursionlimit(6000)
    start = process_time()
    src = ROOT/f'live-{slot}.json.gz'
    data = _read(src)
    assert all(digest(p)==v for p,v in data['pins'].items())
    files = {ROOT/'PROTOCOL.md',Path(__file__),src,Path('scripts/experimental/tt29_rally_rollout.cpp')}
    files.update(Path(m.__file__) for m in (live,policy,native,native.old,native.source,half_table,
        native.trial,native.trial.stand,t,t.A,long,native.advance,native.advance.a,bodymap))
    cases = native.old.cuts(files)
    core = sorted(os.sched_getaffinity(0))[slot]
    os.sched_setaffinity(0,{core})
    setup = t.L.setup
    with patch.object(t.L,'setup',lambda _:setup(core)):
        a,body,sim,stock = native.trial.stand.setup(t)
    memory = Replay(bodymap.Arm())
    rows = []
    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(a):
            for idx,(group,_,g) in enumerate(live.capture.games(files)):
                if group!=slot%2:
                    continue
                for j,p in enumerate(g['points']):
                    if len(p['windows'])<2:
                        continue
                    s = cases[idx,j,1]
                    r = data['rows'][len(rows)]
                    assert r['launch']==p['card']['id']
                    tick,h = live.cap.index(p,1)
                    assert tick==r['cue'] and h['x']==r['h']['x']
                    np.testing.assert_allclose(np.r_[s['q'],s['ref']],np.r_[r['h']['q'],r['h']['ref']],atol=1.e-10,rtol=0.)
                    u = memory.issue(r)
                    unique,inv = np.unique(u,axis=0,return_inverse=True)
                    inv = inv.ravel()
                    with native.source.surface(a,sim,data['level']):
                        out = native.branch(t,long,a,sim,body,s,14,unique)
                    y = out['award'][inv]
                    hit = out['approach'][inv,18]==1
                    assert y[0,0]==r['won'] and hit[0]==r['hit'],r['launch']
                    side = half_table.outcome(y[:,0],out['landing'][inv])
                    rows.append(dict(launch=r['launch'],sides=side.tolist(),hit=hit.tolist(),stable=y.all(1).tolist(),
                                     unique=unique.tolist(),index=inv.tolist(),
                                     branches=len(unique)+2*int(out['award'][:,0].sum())))
                    break
    finally:
        a.close()
        stock.close()
    assert len(rows)==len(data['rows'])
    _write(ROOT/f'case-{slot}.json.gz',dict(rows=rows,cpu=process_time()-start,
           pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run(int(sys.argv[1]))
