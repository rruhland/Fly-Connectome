"""Separate the closing-speed and pitch responses on TT957 short exits."""
from pathlib import Path
from unittest.mock import patch
from time import process_time
import sys
import numpy as np
from . import tt890_contact_frame as P,tt963_low_capacity as H
from .tt4_transfer_trial import _read,_write,_hash

F,C,A,S = H.D.F,H.C,H.A,H.S
ROOT = Path('artifacts/tt964_short_exits')
PLAN = ROOT/'protocol.json'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    p = _read(F.PLAN)
    files = [Path(__file__),Path(H.__file__),F.PLAN,F.ROOT/'early.json',Path(P.__file__),P.PLAN,C.PLAN]
    faults,paid = [],[]
    for i,h in enumerate(_read(F.ROOT/'early.json')['files']):
        f = F.ROOT/f'early-{i:02}.json.gz'
        assert _hash(f)==h
        files.append(f)
        for j,pt in enumerate(_read(f)['points']):
            for k,(w,c) in enumerate(zip(pt['windows'],pt['credit'],strict=True)):
                if not c['legal'] and pt['terminal']['reason']!='own_half':
                    continue
                sample = P.public_sample(w)
                if not sample:
                    assert c['legal']
                    continue
                v = [e['velocity'] for e in pt['events'] if e['kind']=='separation'
                     and e.get('collider')=='learner_racket' and w['t']<=e['step']<=c['t']][-1]
                slow = not c['legal'] and v[1]<2.5 and v[2]>2.5
                r = dict(f=str(f),j=j,k=k,i=i,paid=c['legal'],slow=slow,v=v,x=sample[0].tolist())
                (paid if c['legal'] else faults).append(r)
    assert len(faults)==10
    def key(r):
        return np.array(r['x'])/[.12,.10,.06,1.,1.,1.]
    cases = list(faults)
    for r in faults:
        near = min(paid,key=lambda z:np.linalg.norm(key(z)-key(r)))
        paid.remove(near)
        cases.append(near)
    jobs = {}
    for r in cases:
        jobs.setdefault((r['f'],r['j']),dict(job=dict(f=r['f'],j=r['j']),cases=[]))['cases'].append(r)
    for b in jobs.values():
        b['cases'].sort(key=lambda r:r['k'])
    pins = p['pins']
    for f in [P.PLAN,C.PLAN]:
        pins.update(_read(f)['pins'])
    pins.update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    _write(PLAN,dict(pins=pins,jobs=list(jobs.values()),
        method='Ten own-half failures and ten distinct nearest legal '
        'controls from TT957 by public +10 optics. For each compare '
        'TT890 allocation of plus and minus 0.60 m/s closing speed '
        'to plus and minus 0.18 radians pitch, target zero change in '
        'all other components. Record actual separation velocity and '
        'award. Use slow and high exit tag only for diagnosis. '
        'No player receives a simulator observation.',
        gate='Require at least 19 original agreements. For +closing '
        'speed require >=3 slow-high rescues with >=4 slow-high increases '
        'in forward velocity, at most one previously legal loss and '
        'beat opposite sign. Same rescue/loss and sign gate for pitch. '
        'No increase in amplitude on failure.'))


def assess(env,m,pt,c,mapper,impulse):
    k = c['k']
    w = pt['windows'][k]
    sample = P.public_sample(w)
    window = dict(w,t=w['t']+10,pre=w['pre']+w['ticks'][:10],ticks=w['ticks'][10:])
    d,args = H.T.Q.block(m,dict(pt,windows=[window]),0,0)
    assert np.array_equal(env.engine.predict.arena.joints,args[1])
    edits = np.zeros((5,32,5))
    for i,t in enumerate(np.eye(4)[2:]):
        change = P.effects_to_joints(mapper,impulse,args[1],args[2],sample,t)
        edits[2*i+1,:10] = change
        edits[2*i+2,:10] = -change
    original = C.C.objective
    out = []
    def observe(y,feedback):
        out.extend(feedback.tolist())
        return original(y,feedback)
    with patch.object(C.C,'objective',observe):
        legal = C.teacher(env,d+edits,args)[0]
    return dict(c=c,legal=legal.astype(int).tolist(),response=out,edits=edits[[1,3],:10].tolist())


def path(i):
    return ROOT/f'batch-{i:02}.json'


def run(slot):
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    C.compiled()
    S.C.worker([slot+2])
    a = S.M.WORLD[0][0]
    a.max_steps = 1000000
    m = A.G.motor('combined')
    mapper = P.optical.BodyMap()
    with np.load(P.RESPONSE) as data:
        impulse = data['response']
    with A.G.context(a),S.C.NEAR.local.partner.enabled([]):
        for i,b in enumerate(p['jobs']):
            if i%2!=slot:
                continue
            f = path(i)
            if not f.exists():
                ts = process_time()
                pt = A.episode(b['job'])
                a.launch(pt['shot'],card=pt['card'])
                a.partner.reset(seed=pt['card']['seed'])
                env = A.SimpleNamespace(engine=A.SimpleNamespace(predict=A.L.F.native.Rollout(a,1)))
                t,rows = 0,[]
                for c in b['cases']:
                    while t<pt['windows'][c['k']]['t']+10:
                        end,cap,_ = A.O.advance(a,np.asarray(pt['actions'][t]))
                        assert not end and not cap
                        t += 1
                    rows.append(assess(env,m,pt,c,mapper,impulse))
                _write(f,dict(protocol=_hash(PLAN),rows=rows,cpu=process_time()-ts))
            z = _read(f)
            assert z['protocol']==_hash(PLAN)
            print(i,[r['legal'] for r in z['rows']],flush=True)


def report():
    files,rows,cpu = [],[],0.
    for i,b in enumerate(_read(PLAN)['jobs']):
        f = path(i)
        z = _read(f)
        assert z['protocol']==_hash(PLAN) and [r['c'] for r in z['rows']]==b['cases']
        files.append(_hash(f))
        rows.extend(z['rows'])
        cpu += z['cpu']
    agree = sum(r['legal'][0]==r['c']['paid'] for r in rows)
    y = np.array([r['legal'] for r in rows])
    slow = np.array([r['c']['slow'] for r in rows]) & (y[:,0]==0)
    v = np.array([r['response'] for r in rows])
    up = ((v[slow,:,1]>0)&(v[slow,:,3]>v[slow,:1,3])).sum(0)
    saved = y[slow].sum(0)
    lost = (y[:,0,None]>y).sum(0)
    ok = [j for j,k in [(1,2),(3,4),(4,3)] if agree>=19 and saved[j]>=3 and lost[j]<=1 and (
            saved[j]>saved[k]) and (j!=1 or up[j]>=4)]
    print(agree,slow.sum(),saved,lost,up,y.sum(0),ok)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),files=files,cpu=cpu,agreement=agree,
        slow=int(sum(slow)),saved=saved.tolist(),lost=lost.tolist(),up=up.tolist(),advance=ok))


if __name__=='__main__':
    if sys.argv[1]=='run':
        run(int(sys.argv[2]))
    else:
        globals()[sys.argv[1]]()
