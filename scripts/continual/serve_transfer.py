"""CL251. Compare opening actions from the first credible incoming cue."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import numpy as np
from . import serve_cuts as cap, recall_motor as motor, wide_opening as wide, tool_contrast as trial
from .serve_cuts import ROOT,_read,_write,digest

NAMES = ('stock','wide','late','wait','drag','early','second','third','fourth')


def public(bank,early,lead,late,late_f):
    initial = np.r_[early['q'][:5],early['ref'][:5]]
    path = motor.path
    raw = motor.cam.features(early['x'])[0]
    ref = np.array(late['ref'][:5])
    u,idx,f = bank.choose(early['x'],early['q'],early['ref'])
    p = dict(bank.params)
    p['limits'] = bank.limits
    d,_ = path.issue(p,raw,initial,'metric',32+lead)
    l,_ = path.issue(p,late_f,np.r_[late['q'][:5],ref],'metric',32)
    ids,moves = [],[]
    for i in range(4):
        k,goal,t = path.retrieve(p,f,initial,'metric')
        cmd = path.motion(goal,p['rate'][k],t,initial[5:],p['limits'],32+lead)
        if not i:
            assert k==idx
            np.testing.assert_array_equal(cmd,u[:32+lead])
            wait = path.motion(goal,p['rate'][k],t-lead,ref,p['limits'],32)
        ids.append(k)
        moves.append(cmd)
        p['won'] = p['won']&(p['source']!=p['source'][k])
    return l,wait,d,moves,ids,f,raw


def plans(p,w,lead,player,F,bank,opt):
    tick = {k:np.array(v) for k,v in w['ticks'][0].items()}
    late_f = opt.flight(tick['x'])
    h = w['pre'][-lead]
    goal = wide.correction(late_f[0])
    stock,side = wide.roll_scale.motions(F,bank,tick,player.limits)[[3,3-goal]]
    prefix = np.array(p['actions'][w['t']-lead:w['t']])[:,:5]
    n = min(32,len(w['ticks']))
    np.testing.assert_allclose(stock[:n],np.array(p['actions'][w['t']:w['t']+n])[:,:5],rtol=0.,atol=1.e-10)
    late,wait,drag,moves,ids,f,raw = public(player,h,lead,tick,late_f)
    u = np.stack([*[np.vstack([prefix,item]) for item in (stock,side,late,wait)],drag,*moves])
    assert u.shape==(len(NAMES),32+lead,5) and abs(u).max()<=.80000001
    return u,dict(source=ids,early=f,drag=raw,late=late_f,initial=np.r_[h['q'][:5],h['ref'][:5]])


def run(slot,core):
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long
    from scripts.experimental import tt2054_live_policy as F,tt1730_approach_history as opt
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',motor.BANK,F.BANK,Path('scripts/experimental/tt29_rally_rollout.cpp')}
    files.update(Path(m.__file__) for m in (cap,cap.cap,motor,motor.path,motor.cam,motor.prior,wide,wide.roll_scale,
          trial,trial.access,trial.access.stand,trial.advance,trial.advance.a,trial.half_table,trial.native,t,t.A,
          long,F,F.Q.K,F.W.M,F.Q.T,F.Q.L,opt))
    data = trial.native.checked(ROOT/f'cuts-{slot}.npz',files)
    cases = {tuple(v):{k:x[i] for k,x in data.items()} for i,v in enumerate(data['index'])}
    player = motor.Motor(False)
    with np.load(F.BANK) as b:
        bank = dict(b)
    a,body,sim,stock,guard = trial.access.setup(t,core,np.zeros(3))
    np.testing.assert_array_equal(body.limits,player.limits)
    rows = []
    with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(a):
        for i,p,w,lead in cap.entries(files):
            if i%4!=slot:
                continue
            e = cases.pop((i,w['t']-lead))
            late = cases.pop((i,w['t']))
            u,extra = plans(p,w,lead,player,F,bank,opt)
            first = trial.grade(t,long,a,body,sim,guard,late,0,u[:1,lead:],False)
            assert first['valid'] and first['outcome'][0,0]==p['credit'][0]['legal']
            unique,ids = np.unique(u,axis=0,return_inverse=True)
            result = trial.grade(t,long,a,body,sim,guard,e,lead,unique,True)
            assert result['valid']
            y,approach,side = [result[k][ids.ravel()] for k in ('outcome','approach','award')]
            assert y[0,0]==p['credit'][0]['legal']
            assert bool(approach[0,18])==bool(p['placements']['delivered'][0].get('near_contact'))
            assert first['award'][0]==side[0]
            if approach[0,18]:
                np.testing.assert_allclose(first['approach'][0,0]+lead/60,approach[0,0],rtol=0.,atol=1.e-9)
            rows.append(dict(index=i,launch=p['card']['id'],lead=lead,u=np.pad(u,((0,0),(0,14-lead),(0,0))),
                    award=side,outcome=y,approach=approach,branches=1+result['branches'],**extra))
    assert not cases
    a.close()
    stock.close()
    dest = ROOT/f'trial-{slot}.npz'
    np.savez_compressed(dest,**{k:np.stack([r[k] for r in rows]) for k in rows[0]})
    files.add(dest)
    _write(dest.with_suffix('.json'),dict(cpu=process_time()-start,
            pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    with patch.object(cap.cap,'ROOT',ROOT):
        cap.cap.batch(run,'trial')
