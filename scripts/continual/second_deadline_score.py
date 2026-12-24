"""CL961. Independently solve both impact constraints and check paired play."""
from pathlib import Path
import numpy as np

from . import second_deadline as study, low_rebound_score as replay
from .second_deadline import ROOT, ROLES, SCRIPT, sim
from .rebound_power_score import TAPS, LEVER, FILTERS
from .body_recheck import score


def solve(note):
    h = note['h']
    end = h+note['interval']
    lag = np.array([h,end])[:, None]-np.arange(np.ceil(end))
    columns = []
    for gain, w in zip(LEVER, note['weights'], strict=True):
        p = np.clip(lag[..., None]-np.arange(len(w)), 0., 1.)@w
        rates = []
        for tap in TAPS:
            response = np.convolve(w,tap)
            rate = np.interp(lag-.5, np.arange(-1,len(response)+1), np.r_[0,response,0])
            rates.append(np.where(lag>0,rate*gain*.030,0))
        columns.append(np.stack([p,*rates],axis=-1).transpose(1,0,2).reshape(lag.shape[1],-1))
    design = np.stack(columns,axis=1).reshape(-1,2*(1+len(TAPS)))
    targets = [note['aim'], *[note['demand']]*len(TAPS), 0, *[note['later']]*len(TAPS)]
    ridge = np.diag([.35**2,*[.016**2*len(TAPS)]*len(TAPS)]*2)
    return design[:3]@np.linalg.solve(design.T@design+ridge, np.subtract(targets,note['pending']))


def check(row, ref):
    n = 0
    for t in row['trace']:
        r = t.get('readout') or {}
        if 'interval' in r:
            assert r['later']==(0 if row['role']=='rest' else r['demand'])
            np.testing.assert_allclose(solve(r),r['change'],rtol=0,atol=1e-8)
            n += 1
    return n


def verify(g):
    with sim.experiment(ROOT,SCRIPT,ROLES):
        return score.verify(g)


def decide(result):
    s = result['scores']
    t,b = s['broad'],s['base']
    return dict(fourth=t['triple']>=b['triple']+2, pairs=t['pair']>=b['pair'],
                total=result['effects']['base']['active']['drop_best']>0,
                edges=t['ends'].get('edge',0)<=b['ends'].get('edge',0),
                release=result['tests']['base']['permission'], motion=result['tests']['base']['moving'],
                specific=all(t[k]>s[v][k] for v in ('period','rest') for k in ('all_active','triple')))


def main():
    files = {Path(__file__), FILTERS, Path('artifacts/cl666_motion_frame/results.json')}
    result = replay.paired(study,verify,check,files)
    assert min(result['audited'].values())>0
    result['checks'] = decide(result)
    result['advance'] = all(result['checks'].values())
    replay.save(ROOT,result)


if __name__=='__main__':
    main()
