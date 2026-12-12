"""Share each native prefix and test new right movements on live camera branches."""
from pathlib import Path
from copy import deepcopy
from time import process_time
from unittest.mock import patch
import sys
import numpy as np
from . import tt894_right_course as H
from .tt4_transfer_trial import _read,_write,_hash
from .tt19_view_full_game import digest_json

R,W,C,M = H.R,H.W,H.C,H.M
S,O,P = W.S,W.O,W.P
ROOT = Path('artifacts/tt895_right_rehearsal')
PLAN = ROOT/'protocol.json'
ROLES = ('old','all','repairs','cold','reflect','right','both')


def source(i):
    return H.ROOT/f'trio-{i:02}.json.gz'


def design():
    s = _read(H.ROOT/'summary.json')
    assert s['advance']
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(m.__file__) for m in (H,R,W,C,M,O,P,W.A.roi)]
    files += [Path(__file__),H.PLAN,H.ROOT/'summary.json',C.PLAN,C.ROOT/'summary.json',R.PLAN]
    jobs = []
    for i,digest in enumerate(s['files']):
        f = source(i)
        assert _hash(f)==digest
        files.append(f)
        pt = _read(f)['point']
        cases = []
        for k,(w,c) in enumerate(zip(pt['windows'],pt['credit'],strict=True)):
            if R.right(w['ticks'][0]['x']):
                cases.append(dict(parent=i,leg=k,t=w['t'],paid=c['legal'],
                    arrival=W.A.receipts.arrival(pt['events'],pt['placements']['delivered'][k])))
        if cases:
            jobs.append(cases)
    assert sum(map(len,jobs))==s['right']
    files.extend(C.path(i) for i in range(len(_read(C.PLAN)['cases'])))
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        roles=ROLES,jobs=jobs,
        method='All TT894 right cues. In one native replay of each original '
        'point fork the court and camera history at each onset. Use TT822 '
        'phase alignment with TT893 successful right demonstrations and '
        'changed live optics. Verify every command tape by native reissue. '
        'Crosscheck the last approach of the longest group with a separate '
        'fresh launch and TT822 reference. Compare unconditional, weighted '
        'repair fraction >=.5 and TT823 choice based on prior successes '
        'and mistakes. Sequentially add only the award of the action chosen '
        'on each approach. Initialize empty, reflected left competence from '
        'TT874, earlier TT874 right base awards, or both. Same right motor '
        'and same fixed incoming approaches for all roles. No live games.',
        gate='For direct testing need >=3 net saves, <=1 loss, no spoiled '
        'opening and at least one gain on each half. For cross-wing credit '
        'also require strictly better than both cold and right overall, '
        'plus better than cold on first half. Stop failed arms.'))


def clone(eye,wide,rig):
    # Preserve handles for rendering and use separate hash accumulators.
    fixed = [wide,rig,eye.camera.native]
    memo = {id(v):v for v in fixed}
    memo.update({id(v):v.copy() for v in (eye.K,eye.K_odd)})
    return deepcopy(eye,memo)


def branch(m,pt,c,eye,prev,ref):
    a,(wide,rig,stride,lo,hi) = S.M.WORLD[0]
    w = pt['windows'][c['leg']]
    assert prev.tolist()==w['pre'][-1]['q']
    state = O.save(a)
    sensor = clone(eye,wide,rig)
    active = True
    tape,history = [],[]
    for b in range(170):
        q = a.joints.copy()
        _,x,_,_,_ = sensor.step(c['t']+b,wide,q)
        if b==0:
            assert x.tolist()==w['ticks'][0]['x'] and R.right(x)
            need = m.use(x)
        if x is not None and x[4]>.85:
            active = False
        if b<=10 and x is not None and x[4]<-.85:
            start = b
            block = m.read(b,x)
        u = (m.actor.act('optical',block[b-start],q,prev,ref,(stride,lo,hi))
             if active and b-start<len(block) else np.zeros(6))
        if b<24:
            history.append(dict(x=None if x is None else x.tolist(),q=q.tolist(),ref=ref.tolist()))
            tape.append(u.tolist())
        end,cap,info = O.advance(a,u)
        assert not cap
        prev,ref = q,np.clip(ref+stride*u,lo,hi)
        if end or any(e['kind']=='legal_return' and e['side']==1 for e in info['events']):
            break
    assert history[0]==w['ticks'][0]
    o = O.rally_outcomes(a.events)[c['leg']]
    digest = digest_json(a.events)
    replay = O.branch(c,state,np.array(tape))
    assert (replay['legal'],replay['ticks'],replay['events'])==(o['legal'],b+1,digest)
    O.load(a,state)
    return dict(case=c,history=history,tape=tape,replay=replay,need=need)


def point(m,cases):
    pt = _read(source(cases[0]['parent']))['point']
    a,(wide,rig,stride,lo,hi) = S.M.WORLD[0]
    a.launch(pt['shot'],card=pt['card'])
    a.partner.reset(seed=pt['card']['seed'])
    eye = W.A.roi.observer(rig,a.control_dt,False,wide)
    ref = np.array(_read(S.C.NEAR.source.PLAN)['ready'])
    rows = []
    j = 0
    for c in cases:
        while j<c['t']:
            prev = a.joints.copy()
            eye.step(j,wide,prev)
            u = np.array(pt['actions'][j])
            end,cap,_ = O.advance(a,u)
            assert not end and not cap
            ref = np.clip(ref+stride*u,lo,hi)
            j += 1
        rows.append(branch(m,pt,c,eye,prev,ref))
    return rows


def path(i):
    return ROOT/f'point-{i:02}.json.gz'


def run(slot):
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    S.C.worker([slot])
    a = S.M.WORLD[0][0]
    a.max_steps = 1000000
    m = H.Bank(R.T.X.M.Motor())
    jobs = p['jobs']
    witness = max(jobs,key=lambda v:len(v))[-1]
    with (patch.object(P,'family',R.family),patch.object(S.M.C.core,'draw',P.draw),
          patch.multiple(W,cue=R.right,source=source)):
        for cases in jobs:
            i = cases[0]['parent']
            f = path(i)
            if f.exists():
                assert _read(f)['protocol']==_hash(PLAN)
                continue
            t = process_time()
            with S.C.NEAR.local.partner.enabled([]),P.broadened(a):
                rows = point(m,cases)
            cost = process_time()-t
            proof = None
            if cases[-1]==witness:
                with S.C.NEAR.local.partner.enabled([]),P.broadened(a):
                    exact = W.trial(m,witness)
                    assert rows[-1]==exact
                    proof = digest_json(exact)
            _write(f,dict(protocol=_hash(PLAN),rows=rows,cpu=cost,proof=proof,total=process_time()-t))
            print(i,len(rows),round(cost,2),flush=True)


def report():
    p = _read(PLAN)
    prior = _read(R.PLAN)
    left = prior['lessons']
    right = []
    for i in range(12):
        pt = _read(C.source(i))['point']
        for w,c in zip(pt['windows'],pt['credit'],strict=True):
            x = w['ticks'][0]['x']
            if R.right(x):
                right.append([W.key(x).tolist(),0,int(c['legal'])])
    memories = {k:M.Memory('carry',dict(prior['start'],lessons=v)) for k,v in zip(
        ROLES[3:],([],left,right,right+left),strict=True)}
    rows,files,proofs = [],{},[]
    cost = full = 0.
    for cases in p['jobs']:
        f = path(cases[0]['parent'])
        z = _read(f)
        assert z['protocol']==_hash(PLAN)
        files[f.name] = _hash(f)
        cost += z['cpu']
        full += z['total']
        if z['proof']:
            assert z['proof']==digest_json(z['rows'][-1])
            proofs.append(z['proof'])
        for r,c in zip(z['rows'],cases,strict=True):
            assert r['case']==c and r['replay']['commands']==digest_json(r['tape'])
            a,b = c['paid'],r['replay']['legal']
            key = W.key(r['history'][0]['x'])
            choices = [False,True,r['need']>=.5]
            for m in memories.values():
                route = m.choose(key)
                choices.append(route['use'])
                m.update(dict(route=route,clock=None),b if route['use'] else a)
            rows.append(dict(c,choice=choices,legal=[b if v else a for v in choices]))
    assert len(proofs)==1
    s = W.stats(rows)
    halves = [W.stats([r for r in rows if r['parent']//6==j]) for j in range(2)]
    ok,transfer = [],[]
    for i in range(1,len(ROLES)):
        if (s['gain'][i]>=s['loss'][i]+3 and s['loss'][i]<=1 and
            all(h['gain'][i]>0 for h in halves) and
            not any(not r['leg'] and r['paid'] and not r['legal'][i] for r in rows)):
            ok.append(ROLES[i])
            if (i in (4,6) and s['legal'][i]>max(s['legal'][3],s['legal'][5]) and
                halves[0]['legal'][i]>halves[0]['legal'][3]):
                transfer.append(ROLES[i])
    print(s,halves,ok,transfer)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),rows=rows,stats=s,halves=halves,files=files,
        proof=proofs[0],cpu=cost,total=full,advance=ok,transfer=transfer))


if __name__=='__main__':
    cmd = sys.argv[1]
    globals()[cmd]() if cmd in ('design','report') else run(int(cmd))
