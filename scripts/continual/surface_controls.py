"""CL262. Reconstruct decisions using only earlier factual observations."""
from pathlib import Path
import sys
import os
from time import process_time
from unittest.mock import patch
import numpy as np
from . import range_trials as native,surface_session as live
from .surface_session import ROOT,policy,motor,_read,_write,digest,LEVELS

ROLES = ('online','reset','always','passive','rate','last','average','constant','wins','faults','vertical','locked')


class Histories:
    def __init__(self):
        self.models = {k:policy.Memory() for k in ('online','wins','faults','last')}
        self.errors = []

    def propose(self,player,arm,h):
        f,d = policy.forecast(player,h)
        decisions = {}
        def add(name,estimate,active,mode='coupled',lock=None):
            u,j = policy.action(player,arm,h,estimate,active,mode,lock)
            decisions[name] = (u,j,estimate,active)
            return j
        theta,on = self.models['online'].read()
        full = f+d@theta
        add('online',full,on)
        add('reset',f,False)
        add('always',f,True)
        add('passive',full,False)
        add('rate',full,on,'rate')
        last,enabled = self.models['last'].read()
        add('last',f+d@last,enabled)
        mean = np.mean(self.errors,axis=0) if self.errors else np.zeros(6)
        add('average',f+mean,bool(mean[4]>0 and mean[5]<0))
        add('constant',f+d@[-.1,.08],True)
        for k in ('wins','faults'):
            estimate,enabled = self.models[k].read()
            add(k,f+d@estimate,enabled)
        # Fit a one-dimensional observer on identical history by restricting alpha to zero.
        m = self.models['online']
        vertical = f+d[:,0]*(m.total[0]/m.precision[0,0])
        j = add('vertical',vertical,on)
        add('locked',full,on,lock=j)
        assert tuple(decisions)==ROLES
        return decisions

    def update(self,player,h,label,won):
        if label is None:
            return
        f,d = policy.forecast(player,h)
        error = label[1]-f
        self.errors.append(error)
        self.models['last'] = policy.Memory()
        for k in ('online','wins' if won else 'faults','last'):
            self.models[k].write(d,error)


def verify(player,arm,memory,row):
    h = row['h']
    assert h['x']==row['track'][0]
    assert row['prior']==len(memory.errors)
    np.testing.assert_array_equal(row['estimate'],memory.models['online'].read()[0])
    decisions = memory.propose(player,arm,h)
    assert decisions['online'][1]==row['source'] and decisions['online'][3]==row['active']
    np.testing.assert_array_equal(decisions['online'][0],row['tape'])
    label = motor.cam.measurement(row['track'])
    assert row['won']==any(e['kind']=='legal_return' and e['side']==1 for e in row['events'])
    assert row['hit']==any(e['kind']=='contact' and e['side']==1 for e in row['events'])
    memory.update(player,h,label,row['won'])
    return decisions,label


def run(panel):
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long,tt1065_rotary_transfer as bodymap
    start = process_time()
    src = ROOT/f'live-{panel}.json'
    evidence = _read(src)
    assert all(digest(p)==h for p,h in evidence['pins'].items())
    files = {ROOT/'PROTOCOL.md',Path(__file__),motor.BANK,bodymap.MODEL,src,Path('scripts/experimental/tt29_rally_rollout.cpp')}
    files.update(Path(m.__file__) for m in (live,policy,policy.control,policy.prior,native,native.old,
                 native.source,motor,motor.prior,motor.cam,motor.path,live.capture,live.cap,native.trial,
                 native.trial.stand,t,t.A,long,native.advance,native.advance.a,bodymap))
    cases = native.old.cuts(files)
    setup = t.L.setup
    core = sorted(os.sched_getaffinity(0))[panel]
    with patch.object(t.L,'setup',lambda _:setup(core)):
        a,body,sim,stock = native.trial.stand.setup(t)
    arm,player,mem = bodymap.Arm(),motor.Motor(False),Histories()
    rows = []
    with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(a):
        for idx,(group,path,g) in enumerate(live.capture.games(files)):
            if group!=panel:
                continue
            for j,p in enumerate(g['points']):
                if len(p['windows'])<2:
                    continue
                s = cases[idx,j,1]
                r = evidence['rows'][len(rows)]
                assert r['launch']==p['card']['id']
                tick,h = live.cap.index(p,1)
                assert tick==r['cue'] and h['x']==r['h']['x']
                np.testing.assert_allclose(np.r_[s['q'],s['ref']],np.r_[r['h']['q'],r['h']['ref']],atol=1.e-10,rtol=0.)
                decisions,label = verify(player,arm,mem,r)
                u = np.stack([v[0] for v in decisions.values()])
                unique,inv = np.unique(u,axis=0,return_inverse=True)
                inv = inv.ravel()
                with native.source.surface(a,sim,LEVELS['muted']):
                    out = native.branch(t,long,a,sim,body,s,14,unique)
                y = out['award'][inv]
                hit = out['approach'][inv,18]==1
                assert y[0,0]==r['won'] and hit[0]==r['hit'],(r['launch'],y[0,0],r['won'],hit[0],r['hit'])
                pred = np.array([v[2] for v in decisions.values()])
                rows.append(dict(launch=r['launch'],award=y.tolist(),hit=hit.tolist(),
                      error=(pred-label[1]).tolist() if label is not None else None,
                      source=[int(v[1]) for v in decisions.values()],choice=inv.tolist(),
                      active=[bool(v[3]) for v in decisions.values()],
                      branches=len(unique)+2*int(out['award'][:,0].sum())))
                break
    a.close()
    stock.close()
    assert len(rows)==len(evidence['rows'])
    _write(ROOT/f'panel-{panel}.json',dict(roles=ROLES,rows=rows,cpu=process_time()-start,
           pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run(int(sys.argv[1]))
