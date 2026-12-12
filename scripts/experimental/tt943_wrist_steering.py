"""Try a continuous wrist correction with public predicted error and native feedback."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
import numpy as np
from . import tt942_right_signal as T,tt940_right_probes as U
from .tt4_transfer_trial import _read,_write,_hash
from .tt19_view_full_game import digest_json

A,G,K,R = T.A,T.G,T.K,T.R
S,O,P = K.S,K.O,K.P
ROOT = Path('artifacts/tt943_wrist_steering')
PLAN = ROOT/'protocol.json'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    p = _read(T.PLAN)
    s = _read(T.ROOT/'summary.json')
    cases = [r for r in s['rows'] if r['alert']]
    assert not s['advance'] and len(cases)==13
    files = [Path(__file__),T.PLAN,T.ROOT/'summary.json',U.PLAN,U.ROOT/'summary.json']
    pins = p['pins']
    pins.update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    _write(PLAN,dict(pins=pins,cases=cases,
        method='After the TT942 indicator alone failed purity, collect '
        'actual corrective gains on every flagged case, including all '
        'three flagged wins. TT940 single joint probes could not rescue '
        'a miss but wrist roll had repeatable direction. Use the signed '
        'width excess above half a half-table as proportional error '
        'at +7, gain 1.5, max 1.0 drive change, through +13. Preserve '
        'body feedback and later optical reads, clip commands as usual. '
        'Reissue every changed and unchanged movement, both signs. Learn '
        'whether steering earns legal outcomes. No qualification.',
        gate='Test on a new practice course only with >=3 net, <=1 lost '
        'win, positive net on both cohorts and above reversed direction. '
        'If no rescue, examine earlier wrist timing or another mechanism.'))


def steer(u,m,d,j,x,q,prev,ref,width,sign):
    if sign==0 or not 7<=j<=13:
        return u
    drive = d[j].copy()
    drive[4] -= sign*min(1.,1.5*(width-.38125))
    return m.actor.act('optical',drive,q,prev,ref,m.limits)


def branch(m,r,pt,saved,eye,prev,ref,memory,sign):
    a,(wide,rig,stride,lo,hi) = S.M.WORLD[0]
    O.load(a,saved)
    eye = K.B.clone(eye,wide,rig)
    k = r['k']
    w = pt['windows'][k]
    move = R.M.Motion(m,memory) if r['job']['tag']=='trio' else G.Select(m,memory)
    tape = []
    active = True
    for j in range(170):
        q = a.joints.copy()
        _,x,_,_,_ = eye.step(w['t']+j,wide,q)
        if x is not None and x[4]>.85:
            active = False
        if active:
            u = move.step(j,x,q,prev,ref,(stride,lo,hi))
            if j==7:
                pred = A.prediction(m,x,q,prev,ref,move.d[7:17])
                assert pred==r['pred'] and pred['width']>.7625
            if j>=7:
                u = steer(u,m,move.d,j,x,q,prev,ref,pred['width'],sign)
            if not sign or j<7:
                assert u.tolist()==pt['actions'][w['t']+j]
            tape.append(u.tolist())
        else:
            u = np.zeros(6)
        end,cap,info = O.advance(a,u)
        assert not cap
        prev,ref = q,np.clip(ref+stride*u,lo,hi)
        if end or any(e['kind']=='legal_return' and e['side']==1 for e in info['events']):
            break
    h = K.B.W.A.receipts.arrival(pt['events'],pt['placements']['delivered'][k])
    events = digest_json(a.events)
    replay = O.branch(dict(leg=k,arrival=h),saved,np.array(tape))
    assert (replay['events'],replay['ticks'])==(events,j+1)
    if not sign:
        assert replay['legal']==r['paid']
    return dict(pred=pred,arrival=h,tape=tape,sign=sign,replay=replay,
        exit=[e for e in a.events if e['step']>=w['t'] and e['kind']=='separation'
               and e.get('collider')=='learner_racket'])


def point(m,r):
    a,(wide,rig,stride,lo,hi) = S.M.WORLD[0]
    g = _read(Path(r['job']['f']))
    trio = r['job']['tag']=='trio'
    pts = [g['point']] if trio else g['points']
    pt = pts[r['job']['j']]
    memory = R.T.U.Memory('trio',g['start']) if trio else G.Memory('carry',g['start'])
    for old in pts[:r['job']['j']]+[pt]:
        for v in (old['credit'][:r['k']] if old is pt else old['credit']):
            memory.update(v['eligibility'],v['legal'])
    w = pt['windows'][r['k']]
    assert digest_json(memory.state())==w['memory']
    a.launch(pt['shot'],card=pt['card'])
    a.partner.reset(seed=pt['card']['seed'])
    eye = K.B.W.A.roi.observer(rig,a.control_dt,False,wide)
    ref = np.array(_read(S.C.NEAR.source.PLAN)['ready'])
    for j,u in enumerate(pt['actions'][:w['t']]):
        prev = a.joints.copy()
        eye.step(j,wide,prev)
        end,cap,_ = O.advance(a,np.asarray(u))
        assert not end and not cap
        ref = np.clip(ref+stride*u,lo,hi)
    saved = O.save(a)
    return [branch(m,r,pt,saved,eye,prev,ref,memory,y) for y in (0,1,-1)]


def path(i):
    return ROOT/f'case-{i:02}.json.gz'


def run(slot):
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    S.C.worker([slot])
    a = S.M.WORLD[0][0]
    a.max_steps = 1000000
    motors = dict(trio=R.T.X.M.Motor(),combined=G.motor('combined'))
    for i,r in enumerate(p['cases']):
        if i%3!=slot:
            continue
        f = path(i)
        if not f.exists():
            t = process_time()
            tag = r['job']['tag']
            family = R.family if tag=='trio' else G.Z.family
            with (G.context(a),patch.object(P,'family',family),S.C.NEAR.local.partner.enabled([])):
                rows = point(motors[tag],r)
            _write(f,dict(protocol=_hash(PLAN),r=r,rows=rows,cpu=process_time()-t))
        z = _read(f)
        assert z['protocol']==_hash(PLAN) and z['r']==r
        print(i,[v['replay']['legal'] for v in z['rows']],round(z['cpu'],1),flush=True)


def report():
    s = {}
    cpu,files = 0.,[]
    for i,r in enumerate(_read(PLAN)['cases']):
        z = _read(path(i))
        assert z['protocol']==_hash(PLAN) and z['r']==r
        files.append(_hash(path(i)))
        cpu += z['cpu']
        assert all(digest_json(v['tape'])==v['replay']['commands'] for v in z['rows'])
        s.setdefault(r['job']['tag'],[]).append([int(v['replay']['legal']) for v in z['rows']])
    rows = np.array(sum(s.values(),[]))
    base,new,reverse = rows.sum(0).tolist()
    lost = int(sum((rows[:,0]==1)&(rows[:,1]==0)))
    ok = new-base>=3 and lost<=1 and new>reverse and all(sum(v[1]-v[0] for v in a)>0 for a in s.values())
    print(s,cpu,lost,ok)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),files=files,cpu=cpu,grades=s,lost=lost,advance=ok))


if __name__=='__main__':
    if sys.argv[1]=='run':
        run(int(sys.argv[2]))
    else:
        globals()[sys.argv[1]]()
