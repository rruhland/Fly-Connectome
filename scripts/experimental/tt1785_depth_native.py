"""Replay each successful TT1784 lesson in the full TT1366 arena through award."""
from pathlib import Path
import sys
if __name__=='__main__':
    sys.setrecursionlimit(4000)
import numpy as np
from . import tt1784_whole_stroke as H, tt1397_block_witness as A
from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path('artifacts/tt1785_depth_native')
P,C,B = H.P,H.C,H.B
W = A.W


def verify(a,pt,w,k,u,target):
    a.launch(pt['shot'],card=pt['card'])
    a.partner.reset(seed=pt['card']['seed'])
    prefix = pt['actions'][:w['t']]
    actions = prefix+np.pad(u,((0,80),(0,1))).tolist()
    for j,cmd in enumerate(actions):
        if j==len(prefix):
            np.testing.assert_allclose(a.joints[:5],w['ticks'][0]['q'][:5],atol=1.e-8)
            n = len(a.events)
            assert W.digest_json(a.events)==W.digest_json(pt['events'][:n])
        _,_,end,cap,_ = a.exchange(np.asarray(cmd),W.W.motor.MP.FAR_COMMAND)
        assert not cap and not end
        if j>=len(prefix) and any(e['kind']=='legal_return' and e['side']==1 for e in a.events[n:]):
            break
    award, = [e for e in a.events[n:] if e['kind']=='legal_return' and e['side']==1]
    sep = next(e for e in a.events[n:] if e.get('collider')=='learner_racket')
    diff = float(np.max(abs(np.array(target)-sep['velocity'])))
    assert diff<1.e-7
    return dict(launch=pt['card']['id'],leg=k,matched_events=n,award=award,exit_error=diff,
                commands=j+1-len(prefix),rates=u.tolist())


def run(slot):
    slot = int(slot)
    P.S.C.worker([slot])
    a = P.S.M.WORLD[0][0]
    a.max_steps = 1000000
    m,coef = P.T.motor('prior'),B.H.C.S.R.Arm().coef
    files = [Path(__file__),Path(H.__file__),H.PLAN,C.DATA,Path(A.__file__),Path(W.__file__)]
    rows = []
    with P.T.course(a),H.D.PANELS['tt1366'].enabled(a),P.S.C.NEAR.local.partner.enabled([]):
        for i in range(4):
            src = H.ROOT/f'run-{i}.json'
            files.append(src)
            s = _read(src)
            assert s['protocol']==_hash(H.PLAN)
            for name in ['cold','warm']:
                if not s[name]['paid']:
                    continue
                r,pt,w,_,_ = next(v for v in C.load(m,0) if v[0]['prefix']==s['prefix'])
                t = w['ticks'][0]
                u, = B.motion(t['x'],t['ref'],m.limits,coef,s[name]['chosen'])
                v = verify(a,pt,w,r['leg'],u,s[name]['exit'])
                print(name,v['launch'],v['exit_error'],flush=True)
                rows.append(dict(role=name,**v))
    ROOT.mkdir(exist_ok=True)
    _write(ROOT/'summary.json',dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},rows=rows))


if __name__=='__main__':
    run(sys.argv[1])
