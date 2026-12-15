"""CL057. Empirical changes in the whole drive from matched practice motions."""
from pathlib import Path
import sys
from time import process_time

import numpy as np
from scipy.optimize import lsq_linear
from . import motion_capture as cap, pass_feedback as feedback, stand
from .live_score import _read,_write,digest

ROOT = cap.ROOT
DATA = ROOT/'movement.npz'
ROLES = ('original','inverse','reference','reversed')
SCALE = np.array([1.,1.,1.,.4,.4,.4,.04])


def adjust(u,ref,limits,tick,coef):
    """Translate three successive desired reference knots, then enforce all limits."""
    stride,lo,hi = limits[:,:5]
    coef = np.asarray(coef).reshape(-1,3,5)
    x = np.arange(1,len(u)+1)*3./tick
    weights = np.maximum(0.,1.-abs(np.minimum(x,3.)[:,None]-np.arange(1,4)))
    delta = np.einsum('tk,nkj->ntj',weights,coef)
    desired = np.array(ref[:5]).copy()
    actual = np.tile(desired,(len(coef),1))
    tapes = np.empty_like(delta)
    for j,v in enumerate(u):
        desired = np.clip(desired+v*stride,lo,hi)
        tapes[:,j] = np.clip((np.clip(desired+delta[:,j],lo,hi)-actual)/stride,-.8,.8)
        actual = np.clip(actual+tapes[:,j]*stride,lo,hi)
    return tapes


def response(arm,q):
    """Two readings of each drive. The final normal faces the opponent."""
    out = arm.pose(q.reshape(-1,5)).reshape(-1,2,6)
    normals = out[:,1,3:]*np.sign(out[:,1,4:5])
    return np.column_stack([out[:,1,:3],normals,60*(out[:,1,1]-out[:,0,1])])


def solve(observations,lesson):
    """Learn the response from paired perturbations and compute one direct edit."""
    slopes = (observations[:15]-observations[15:])/.40
    ok = np.isfinite(slopes).all(1)
    coef = np.zeros(15)
    if ok.any():
        mat = np.vstack([SCALE[:,None]*slopes[ok].T,.05*np.eye(ok.sum())])
        target = np.r_[lesson,np.zeros(4+ok.sum())]
        result = lsq_linear(mat,target,bounds=(-.5,.5),method='bvls')
        assert result.success
        coef[ok] = result.x
    return coef


def run():
    sys.setrecursionlimit(5000)
    start = process_time()
    from scripts.experimental import tt2310_rapid_practice as t,tt2052_policy_transfer as s
    from scripts.experimental import tt2054_live_policy as player,tt1432_long_cut as long
    from scripts.experimental import tt1065_rotary_transfer as body
    meta = _read(ROOT/'cuts.json')
    assert all(digest(k)==h for k,h in meta['pins'].items())
    with np.load(cap.DATA) as f:
        data = dict(f)
    with np.load(player.BANK) as f:
        bank = dict(f)
    lessons = _read(feedback.ROOT/'results.json')['groups']['stand']
    a,m,sim,stock = stand.setup(t)
    np.testing.assert_allclose(m.limits,data['limits'])
    arm = body.Arm()
    records,check = [],[]
    with t.L.P.S.C.NEAR.local.partner.enabled([]),s.L.P.T.course(a):
        for idx,(row,r) in enumerate(zip(data['index'],lessons,strict=True)):
            i,j,k = row
            assert list(row)==[r['i'],r['j'],r['k']]
            p = _read(cap.rd.BASE/f'fixed-{i:02}.json.gz')['points'][j]
            w = p['windows'][k]
            tick = {k:np.array(v) for k,v in w['ticks'][0].items()}
            c = long.P.cache._Cut(data['state'][idx],bool(data['received'][idx]),long.D.args(w,m,0))
            latch = bool(data['latch'][idx])
            u = player.gesture(tick,m.limits,bank,1)
            n = min(32,len(w['ticks']))
            np.testing.assert_allclose(u[:n],data['commands'][idx,:n],atol=1.e-10)
            obs,trace = t.C.R.trial(a,sim,c,latch,u[None])
            hit,win = bool(obs['approach'][0,18]),bool(obs['legal'][0])
            assert (hit,win)==(r['contact'],r['won']),(i,k,hit,win,r['contact'],r['won'])
            check.append(dict(index=idx,win=win,hit=hit))
            if r['reason']!='clear':
                continue
            h = r['tick']-2
            assert 2<h<32
            ref = tick['ref']
            z = np.vstack([np.eye(15),-np.eye(15)])*.20
            variations = adjust(u,ref,m.limits,h,z)
            probes,readings = t.C.R.trial(a,sim,c,latch,variations)
            enc = response(arm,readings[:,h-1:h+1,6:11])
            goals = response(arm,readings[:,h-2:h,11:16])
            lesson = np.array(r['lesson'])
            coef = np.stack([np.zeros(15),solve(enc,lesson),solve(goals,lesson),solve(enc,-lesson)])
            actions = adjust(u,ref,m.limits,h,coef)
            np.testing.assert_allclose(actions[0],u,atol=1.e-10)
            actions[0] = u
            out,logs = t.C.R.trial(a,sim,c,latch,actions)
            y = out['legal'].astype(bool)
            assert y[0]==win
            paired = np.zeros((len(y),2),bool)
            if np.any(y):
                for sign,dz in enumerate((-.001,.001)):
                    alt = t.A.shifted(a,c,dz)
                    paired[y,sign] = s.D.score(a,sim,alt,latch,actions[y])['legal']
            actual = response(arm,logs[:,h-1:h+1,6:11])
            records.append(dict(index=idx,high=r['high'],tick=h,coef=coef,tapes=actions,
                           probes=enc,reference=goals,probe_win=probes['legal'].astype(bool),
                           lesson=lesson,response=actual,win=y,stress=paired,approach=out['approach'],
                           departure=out['exit'],landing=out['landing']))
            print(i,k,h,y.astype(int),out['approach'][:,18].astype(int),
                  np.round(1000*(actual[1,:3]-actual[0,:3])),flush=True)
    assert len(check)==21 and len(records)==6
    np.savez_compressed(DATA,**{k:np.stack([r[k] for r in records]) for k in records[0]})
    files = [cap.PLAN,DATA,cap.DATA,ROOT/'cuts.json',feedback.ROOT/'results.json',body.MODEL,
             player.BANK,Path(player.__file__),Path(t.C.R.__file__),Path(__file__)]
    _write(ROOT/'checks.json',dict(controls=check,cpu=process_time()-start,
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))
    a.close()
    stock.close()


if __name__=='__main__':
    run()
