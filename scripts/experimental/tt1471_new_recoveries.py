"""Native replay of the four TT1453 teacher solutions outside late correction coverage."""
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch
import numpy as np
from . import tt1453_motion_prior as A, tt1470_wing_contact as G, tt1246_joint_transfer as N
from .tt4_transfer_trial import _hash,_read,_write

ROOT = Path('artifacts/tt1471_new_recoveries')
PLAN = ROOT/'protocol.json'
P,D,R = A.P,A.D,A.P.R


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    earlier = _read(G.ROOT/'summary.json')['rows']
    cases = []
    for r,s in zip(earlier,_read(A.ROOT/'summary.json')['rows'],strict=True):
        assert r['prefix']==s['prefix']
        if not (r['prior'] or r['lesson_legal'] or r['sweep_legal']) and any(s['legal']):
            cases.append(dict(prefix=r['prefix'],action=s['legal'].index(True)))
    assert len(cases)==4
    files = [Path(m.__file__) for m in (A,G,D,R,N,R.O)]+[Path(__file__),G.ROOT/'summary.json',
             A.ROOT/'summary.json',A.BANK,A.PLAN,D.ROOT/'summary.json']
    _write(PLAN,dict(cases=cases,pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
            method='For all four TT1453 solutions on the nine TT1470 faults reissue the '
            'prior commands then the first successful training intervention regenerating '
            'the target history from the public camera and body at onset. Use the live '
            'outgoing stop. Verify events and commands independently. Record face and '
            'separation. The action index is teacher selected from the same approach. '
            'Feasibility only. No player or generalization claim.'))


def trial(a,m,bank,r,j):
    pt = _read(Path(r['f']))['points'][r['point']]
    k = r['leg']
    w = pt['windows'][k]
    d = pt['placements']['delivered'][k]
    case = dict(leg=k,arrival=R.O.A.receipts.arrival(pt['events'],d))
    center = _read(A.PLAN)['center']
    with P.T.course(a),D.PANELS[r['panel']].enabled(a),P.S.C.NEAR.local.partner.enabled([]):
        state = R.setup(a,pt,w,0)
        assert state[-1]==w['pre']
        base = R.O.branch(case,state[0],np.asarray(pt['actions'][w['t']:w['t']+170]))
        assert base['legal']==r['paid']==False

        class Select:
            def __init__(self,m,mem):
                pass

            def step(self,i,x,q,prev,ref,limits):
                if i==0:
                    t = dict(x=x,q=q,ref=ref)
                    paths,_ = A.targets(t,center,bank)
                    self.u = A.drive(t,paths[j-1:j],limits)[0]
                return np.r_[self.u[i],0.] if i<20 else np.zeros(6)

        with patch.object(P.T,'Select',Select):
            b = N.trial(a,m,state,pt,case,None,np.zeros(6),1)
        assert b['replay']['commands']==R.digest_json(b['tape'])
        events = [e for e in a.events if e['step']>w['t']]
        hit = next((i for i,e in enumerate(events) if e.get('side')==1 and e['kind']=='contact'),None)
        detail = None
        if hit is not None:
            exit_v = events[hit+1]['velocity']
            data = dict(leg=0,touched=True,checks=[None,None,dict(exit=exit_v)])
            point = dict(windows=[dict(t=w['t'],ticks=b['packets'])],events=events)
            detail = G.geometry(A.M.R.Arm(),data,point)
        return dict(base=base,branch=b,geometry=detail)


def run(slot):
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for src in (p,_read(A.PLAN)) for f,h in src['pins'].items())
    P.S.C.worker([int(slot)])
    a = P.S.M.WORLD[0][0]
    a.max_steps = 1000000
    m = P.T.motor('prior')
    with np.load(A.BANK) as f:
        bank = dict(f)
    store = {r['prefix']:r for r in _read(D.ROOT/'summary.json')['rows']}
    rows = []
    for i,g in enumerate(p['cases']):
        r = store[g['prefix']]
        f = ROOT/f'case-{i:02}.json.gz'
        if not f.exists():
            start = process_time()
            z = trial(a,m,bank,r,g['action'])
            _write(f,dict(protocol=_hash(PLAN),cpu=process_time()-start,**g,**z))
        v = _read(f)
        assert v['protocol']==_hash(PLAN) and v['prefix']==g['prefix']
        paid = v['branch']['replay']['legal']
        rows.append(dict(**g,launch=r['launch'],legal=paid,geometry=v['geometry'],digest=_hash(f)))
        print(i,r['launch'],paid,round(v['cpu'],2),flush=True)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),rows=rows))


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
