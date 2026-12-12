"""Transfer only the common direction of early joint drive across measured launches."""
from copy import deepcopy
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import tt1245_early_coach as C, tt1210_rapid_onset as R
from .tt4_transfer_trial import _read,_write,_hash

ROOT = Path('artifacts/tt1246_joint_transfer')
PLAN = ROOT/'protocol.json'
HORIZON = 6


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    src = _read(C.ROOT/'summary.json')
    assert src['protocol']==_hash(C.PLAN)
    assert sum(not r['before'] and r['after'] for r in src['rows'])>=5
    assert sum(r['after']-r['before'] for r in src['rows'])>=3
    files = [Path(__file__),C.PLAN,C.ROOT/'summary.json',R.PLAN,Path(R.__file__)]
    for r in src['rows']:
        f = C.ROOT/f"case-{r['i']:02}.json.gz"
        assert _hash(f)==r['digest']
        files.append(f)
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='TT1245 rescue minus original motor at onset averaged over '
        'first six commands. For each of the 19 fast-partner cases hold '
        'out all shots of the same launch. Query four nearest onset optics '
        'from remainder. If at least two rescues and fewer previous wins '
        'than rescues, transfer 1/3 median rescue difference capped at .20 '
        'per joint. Original, edit, and sign reversal. Preserve continuing '
        'body and camera feedback and reissue commands natively. Isolated '
        'historical strokes. Each credited response starts from the recorded '
        'learner state. The prior can recall its own earlier outcomes.',
        gate='At least two net wins, no more than one spoil, positive '
        'difference vs sign reversal to continue. Never change openings.'))


def vector(x):
    u,y,z,v,vy,vz = x[:6]
    t = (vz+np.sqrt(max(0.,vz**2+19.62*(z-.78))))/9.81
    return np.array([(u+v*(-1.35-y)/vy)/.19,vy/.70,-(y+vy*t)/.20,v/1.30])


def lesson(z):
    c = z['case']
    old = _read(Path(c['origin']))['points'][c['point']]
    w = old['windows'][c['leg']]
    assert w['t']==z['onset'] and w['ticks'][0]==z['history'][14]
    shift = np.array(z['tape'][:HORIZON])-np.array(old['actions'][w['t']:w['t']+HORIZON])
    return dict(launch=c['id'],before=c['paid'],after=z['replay']['legal'],
                x=vector(w['ticks'][0]['x']),bias=shift.mean(0))


def readout(lessons,held,x):
    d = vector(x)
    ids = [i for i,r in enumerate(lessons) if r['launch']!=held]
    use = sorted(ids,key=lambda i:np.linalg.norm(lessons[i]['x']-d))[:4]
    saved = [i for i in use if not lessons[i]['before'] and lessons[i]['after']]
    wins = sum(lessons[i]['before'] for i in use)
    bias = np.zeros(6)
    if len(saved)>=2 and len(saved)>wins:
        bias = np.clip(np.median([lessons[i]['bias'] for i in saved],axis=0)/3.,-.2,.2)
    return dict(neighbors=use,saved=saved,wins=wins,bias=bias.tolist())


def trial(a,m,state,pt,c,mem,bias,sign):
    w = pt['windows'][c['leg']]
    wide,rig,stride,lo,hi = R.S.M.WORLD[0][1]
    saved,vision,cam,ref,pre = state
    R.O.load(a,saved)
    eye = R.O.A.roi.observer(rig,a.control_dt,False,wide)
    eye.base = deepcopy(vision,{id(rig):rig})
    eye.camera.prior = deepcopy(cam)
    m.pre = pre
    prev = np.array(pre[-1]['q'])
    move = R.T.Select(m,deepcopy(mem))
    tape,packets = [],[]
    active = True
    for j in range(170):
        q = a.joints.copy()
        u = np.zeros(6)
        if active:
            _,x,_,_,_ = eye.step(w['t']+j,wide,q)
            packet = dict(x=None if x is None else x.tolist(),q=q.tolist(),ref=ref.tolist())
            if not j:
                assert packet==w['ticks'][0]
            if x is not None and x[4]>.85:
                active = False
            if active:
                u = move.step(j,x,q,prev,ref,m.limits)
                if j<HORIZON:
                    u = np.clip(u+sign*np.asarray(bias),-.8,.8)
                if not sign and j<len(w['ticks']):
                    assert u.tolist()==pt['actions'][w['t']+j]
                packets.append(packet)
        tape.append(u.tolist())
        end,cap,info = R.O.advance(a,u)
        assert not cap
        ref = np.clip(ref+stride*u,lo,hi)
        prev = q
        if end or any(e['kind']=='legal_return' and e['side']==1 for e in info['events']):
            break
    events = R.digest_json(a.events)
    replay = R.O.branch(c,saved,np.array(tape))
    assert replay['events']==events and replay['ticks']==len(tape)
    if not sign:
        assert replay['legal']==c['paid']
    return dict(sign=sign,packets=packets,tape=tape,replay=replay)


def run(slot):
    assert all(_hash(Path(f))==v for f,v in _read(PLAN)['pins'].items())
    samples = [_read(C.ROOT/f'case-{i:02}.json.gz') for i in range(19)]
    lessons = list(map(lesson,samples))
    R.S.C.worker([int(slot)])
    a = R.S.M.WORLD[0][0]
    a.max_steps = 1000000
    m = R.T.motor('prior')
    rows = []
    for i,s in enumerate(samples):
        with R.T.course(a),C.N.S.enabled(a),R.S.C.NEAR.local.partner.enabled([]):
            c = s['case']
            g = _read(Path(c['origin']))
            j,k = c['point'],c['leg']
            pt = g['points'][j]
            w = pt['windows'][k]
            choice = readout(lessons,c['id'],w['ticks'][0]['x'])
            row = dict(i=i,launch=c['id'],choice=choice,outcomes=[c['paid']]*3)
            if any(choice['bias']):
                start = process_time()
                mem = R.T.Memory('carry',g['start'])
                for n,p in enumerate(g['points'][:j+1]):
                    for entry in p['credit'][:k if n==j else None]:
                        mem.update(entry['eligibility'],entry['legal'])
                assert R.digest_json(mem.state())==w['memory']
                state = R.setup(a,pt,w,0)
                assert state[-1]==w['pre']
                branches = [trial(a,m,state,pt,c,mem,choice['bias'],sign) for sign in (0,1,-1)]
                f = ROOT/f'case-{i:02}.json.gz'
                _write(f,dict(protocol=_hash(PLAN),choice=choice,branches=branches))
                row.update(digest=_hash(f),cpu=process_time()-start,
                           outcomes=[b['replay']['legal'] for b in branches])
                print(i,row['outcomes'],round(row['cpu'],1),flush=True)
            rows.append(row)
    counts = np.array([r['outcomes'] for r in rows]).sum(0).tolist()
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),counts=counts,rows=rows))
    print(counts)


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
