"""CL254. Fresh image observations of the two archived serve panels."""
from contextlib import nullcontext
from pathlib import Path
from time import process_time
from unittest.mock import patch
import os
import sys
import numpy as np
from . import serve_stream as runtime,risk_repeat as repeat
from .serve_stream import ROOT,BANK,motor
from .risk_repeat import prior,cap,digest,_read,_write

PLAN = ROOT/'PROTOCOL.md'


def export():
    files = {Path(__file__),PLAN,Path(runtime.__file__),Path(runtime.risk.__file__),Path(prior.__file__),motor.BANK}
    files.update(Path(x.__file__) for x in (motor,motor.cam,motor.prior,motor.path))
    practice,_,_ = prior.load(files)
    r = runtime.risk.Risk('nearest')
    for _,z,won in practice:
        r.add(r.features(**z),won)
    np.savez_compressed(BANK,features=r.rows,legal=~np.array(r.faults))
    files.add(BANK)
    _write(ROOT/'export.json',dict(n=len(r.rows),faults=sum(r.faults),
           pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


def check(a,res,ready,live,roi,game,F,bank,gate,p):
    camera,rig,stride,lo,hi = res
    a.launch(p['shot'],card=p['card'])
    a.partner.reset(seed=p['card']['seed'])
    sensor = roi.observer(rig,a.control_dt,False,camera)
    actor = game.Policy(None).base
    clock = game.A.phase_player()
    ref = np.array(ready)
    gate.reset()
    history = []
    decision = onset = end = None
    for t in range(240):
        q = a.joints.copy()
        _,x,*_ = sensor.step(t,camera,q)
        u = actor.command(x,q,ref,stride,lo,hi)
        clock.command(x,q,ref,stride,lo,hi)
        if onset is None:
            if x is not None and x[4]<-.85 and clock.prior.age==0:
                onset = t
                tape = gate.onset()
                if tape is None:
                    tape = F.gesture(dict(x=x,q=q,ref=ref),np.asarray([stride,lo,hi]),bank,1)
            else:
                replacement = gate.command(x,q,ref)
                if decision is None and gate.neighbor is not None:
                    decision = t
                if replacement is not None:
                    u = replacement
        if onset is not None and end is None:
            if x is not None and x[4]>.85:
                end = t
            else:
                j = t-onset
                u = np.r_[tape[j],0.] if j<32 else np.zeros(6)
        history.append(u.copy())
        _,_,done,caplimit,_ = a.exchange(u,live.S.MP.FAR_COMMAND)
        assert not caplimit
        ref = np.clip(ref+stride*u,lo,hi)
        won = sum(e['kind']=='legal_return' and e['side']==1 for e in a.events)==2
        if done or won:
            break
    else:
        raise RuntimeError('unresolved opening')
    return decision,onset,end,np.stack(history),won


def cases(files,slot):
    practice,_,_ = prior.load(files)
    for g,root in enumerate((prior.ROOT,repeat.ROOT)):
        meta = root/'results.json'
        files.add(meta)
        info = _read(meta)
        assert all(digest(k)==h for k,h in info['pins'].items())
        with (repeat.context() if g else nullcontext()):
            d,_ = prior.transfer.load(files)
            for i,p,w,lead in cap.entries(files):
                if i%4==slot:
                    row = info['records']['nearest'][i]
                    index = [r[0] for r in practice].index(row['neighbors'][0])
                    yield g,i,p,w,lead,row,index,d['u'][i,row['action']]


def run(slot,core):
    from scripts.experimental import tt1188_switch_witness as w,tt2260_low_after_high as far
    from scripts.experimental import tt571_consolidation as game,tt549_signed_onset as live,tt546_install as roi
    from scripts.experimental import tt2054_live_policy as F
    start = process_time()
    os.sched_setaffinity(0,{core})
    stand = cap.opening.live.base.stand
    files = {PLAN,Path(__file__),ROOT/'export.json',live.S.C.NEAR.source.PLAN,F.BANK}
    files.update(Path(m.__file__) for m in (stand,w,far,game,game.A,live,roi,roi.ROI,live.S.C,live.S.V,
                        F,F.Q.K,F.W.M,F.Q.L,F.Q.T,cap,prior.transfer,repeat,runtime))
    ready = _read(live.S.C.NEAR.source.PLAN)['ready']
    with np.load(F.BANK) as f:
        bank = dict(f)
    gate = runtime.Gate()
    rows = []
    with stand.arena_context():
        live.S.C.worker([core])
        a,res = live.S.M.WORLD[0]
        cap.opening.geometry(a.model,'stock')
        a.max_steps = 1000000
        with patch.object(w.N,'S',far),w.N.course(a),live.S.C.NEAR.local.partner.enabled([]):
            for g,i,p,win,lead,row,index,expected in cases(files,slot):
                tick,onset,end,u,won = check(a,res,ready,live,roi,game,F,bank,gate,p)
                assert onset==win['t'] and tick==onset-lead,(i,tick,onset,win['t'],lead)
                assert gate.neighbor==index and bool(row['action'])==(gate.tape is not None)
                assert won==row['legal'],(i,row['launch'],won)
                until = min(end or len(u),onset+32)
                prefix = tick if row['action'] else onset
                np.testing.assert_allclose(u[:prefix],p['actions'][:prefix],rtol=0.,atol=1.e-10)
                np.testing.assert_allclose(u[tick:until,:5],expected[:until-tick],rtol=0.,atol=1.e-10)
                assert abs(u[:,5]).max()<1.e-10 and abs(u).max()<=.8,(abs(u[:,5]).max(),abs(u).max())
                rows.append(dict(group=g,index=i,launch=row['launch'],cue=tick,onset=onset,active=until-tick,
                        choice=row['action'],neighbor=index,gripper=float(abs(u[:,5]).max()),won=won,hash=live.digest_json(u.tolist())))
                print(slot,g,i,round(process_time()-start,1),flush=True)
    _write(ROOT/f'optical-{slot}.json',dict(cpu=process_time()-start,rows=rows,
           pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    if 'export' in sys.argv:
        export()
    else:
        assert all(digest(k)==v for k,v in _read(ROOT/'export.json')['pins'].items())
        with patch.object(cap.cap,'ROOT',ROOT):
            cap.cap.batch(run,'optical')
