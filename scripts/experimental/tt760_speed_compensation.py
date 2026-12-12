"""Compensate reduced approach speed with a learned inverse of the arm response."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
import numpy as np
from . import tt755_slow_sight as D, tt758_wide_response as W
from .tt4_transfer_trial import _read,_write,_hash

V,O,S,A,P = D.V,D.O,D.S,D.A,D.P
ROOT = Path('artifacts/tt760_speed_compensation')
PLAN = ROOT/'protocol.json'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    p = D.check()
    files = [Path(__file__),Path(W.__file__),Path(D.__file__),D.PLAN,D.ROOT/'summary.json',
             W.PLAN,W.ROOT/'summary.json',P.H.MODEL]
    for f,d in _read(D.ROOT/'summary.json')['files'].items():
        assert _hash(D.ROOT/f)==d
        files.append(D.ROOT/f)
    _write(PLAN,dict(jobs=V.assign(p['cases']),target=p['target'],
        pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='TT755 relative wait, unchanged real optical input from the archive at release. '
        'Same 11 historical reset receipts. After original correction, increase normal '
        'velocity by .84/1.84 times approach speed deficit relative to 3.7 m/s. Use the '
        'TT758 ramp and original bounded inverse. Also test opposite sign. Reissue all '
        'tapes, require agreement with original relative control. No clock tuning.',
        gate='Advance for live sight test only with >=3 net saves vs relative, <=1 loss, '
        '>=1 of three descending failures saved and better than reverse.'))


def increase(m,x,q,prev,ref,d):
    _,t,path = m.predict(x,q,prev,ref,d)
    mat,_ = W.L.system(m,t,path)
    speed = .84/1.84*max(0.,3.7+x[4])
    b = []
    for i in range(round(t)-1,round(t)+2):
        if 1<=i<=10:
            n = m.mapper.predict(path[i])[0,3:]
            b.append(np.r_[speed*(i-t)/60.*n*np.sign(n[1]),np.zeros(3)])
    u = W.L.bounded(mat,np.concatenate(b))
    return u.reshape(10,5),float(speed)


def branch(m,pt,k,target):
    a,(_,_,stride,lo,hi) = S.M.WORLD[0]
    ticks = pt['windows'][k]['ticks']
    wait = D.wait(ticks,target)
    obs = ticks[10+wait]['x']
    cutoff = pt['credit'][k]['eligibility']['cutoff']
    case = dict(leg=k,arrival=A.receipts.arrival(pt['events'],pt['placements']['delivered'][k]))
    state = O.save(a)
    prev,ref = np.array(ticks[9]['q']),np.array(ticks[10]['ref'])
    for _ in range(wait):
        prev = a.joints.copy()
        end,cap,_ = O.advance(a,np.zeros(6))
        assert not end and not cap
    q = a.joints.copy()
    mid = O.save(a)
    h = [dict(q=prev),dict(q=q,ref=ref)]
    base = m.policy.read(10,obs)[0][10:]
    d,e = m.readout(D.Cut(cutoff),obs,q,prev,ref,base)
    u,speed = increase(m,obs,q,prev,ref,d)
    results = []
    for sign in (0,1,-1):
        r = V.N.execute(case,mid,h,d+sign*u,m.actor,False)
        tape = [[0.]*6 for _ in range(wait)]+r['tape']
        replay = O.branch(case,state,np.array(tape))
        assert (replay['legal'],replay['events'],replay['ticks'])==(r['legal'],r['events'],r['ticks']+wait)
        results.append(dict(replay,tape=tape))
    O.load(a,state)
    return dict(case,results=results,delay=wait,decision=e,speed=speed,descending=ticks[10]['x'][5]<0)


def run(part):
    p = W.check()
    D.check()
    S.C.worker([part])
    a,(_,_,stride,lo,hi) = S.M.WORLD[0]
    a.max_steps = 1000000
    m = P.Motor()
    for c in p['jobs'][part]:
        f = ROOT/V.path(c).name
        if f.exists():
            assert _read(f)['protocol']==_hash(PLAN)
            continue
        start = process_time()
        pt = _read(Path(c['file']))['points'][c['point']]
        original = _read(D.ROOT/f.name)['rows']
        rows,cursor = [],0
        with patch.object(S.M.C.core,'draw',A.DRAW),S.C.NEAR.local.partner.enabled([]):
            a.launch(pt['shot'],card=pt['card'])
            a.partner.reset(seed=pt['card']['seed'])
            ref = np.array(_read(S.C.NEAR.source.PLAN)['ready'])
            for k,v in zip(c['legs'],original,strict=True):
                w = pt['windows'][k]
                t = w['t']+10
                for u in pt['actions'][cursor:t]:
                    prev = a.joints.copy()
                    end,cap,_ = O.advance(a,u)
                    assert not end and not cap
                    ref = np.clip(ref+stride*u,lo,hi)
                r = w['ticks']
                assert (a.joints.tolist(),prev.tolist(),ref.tolist())==(r[10]['q'],r[9]['q'],r[10]['ref'])
                row = branch(m,pt,k,p['target'])
                b = v['results'][3]
                assert all(b[key]==val for key,val in row['results'][0].items())
                assert row['decision']==b['decision'] and row['delay']==b['delay']
                rows.append(row)
                cursor = t
        _write(f,dict(protocol=_hash(PLAN),source=c,rows=rows,cpu=process_time()-start))
        print(part,c['parent'],[[v['legal'] for v in r['results']] for r in rows],flush=True)


def report():
    p = W.check()
    files = [ROOT/V.path(c).name for c in sum(p['jobs'],[])]
    trials = [_read(f) for f in files]
    assert all(t['protocol']==_hash(PLAN) for t in trials)
    rows = sum((t['rows'] for t in trials),[])
    s = W.stats(rows,True)
    cold = W.stats([v for v in rows if v['descending']],False)
    cold.pop('advance')
    a,b,c = s['legal']
    s['advance'] = b>=a+3 and s['lost'][1]<=1 and b>c and cold['save'][1]>=1
    print(s,cold)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),roles=['relative','faster','slower'],
        stats=s,descending=cold,cpu=sum(t['cpu'] for t in trials),files={f.name:_hash(f) for f in files}))


if __name__=='__main__':
    cmd = sys.argv[1]
    if cmd=='design':
        design()
    else:
        with patch.multiple(W,ROOT=ROOT,PLAN=PLAN):
            report() if cmd=='report' else run(int(cmd))
