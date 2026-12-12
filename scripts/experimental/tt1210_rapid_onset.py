"""Does moving direct stroke onset earlier recover fast, deep incoming balls?"""
from copy import deepcopy
from pathlib import Path
from time import process_time
from math import sqrt
import sys

import numpy as np

from . import tt1189_early_games as B, tt652_same_ball as O
from .tt4_transfer_trial import _hash, _read, _write
from .tt19_view_full_game import digest_json

N,T,S = B.N,B.N.T,B.N.G.S
ROOT = Path('artifacts/tt1210_rapid_onset')
PLAN = ROOT/'protocol.json'
LEVEL = (0.,.40,.32,.24)


def trigger(x,distance):
    """Public descending flight only, evaluated before the ordinary onset."""
    if x is None or not (-.50<x[1]<=-distance) or x[4]>-4.4 or x[5]>=0.:
        return False
    t = (x[5]+sqrt(max(0.,x[5]**2+19.62*(x[2]-.78))))/9.81
    return -x[1]-t*x[4]>=.65


def onset(w,distance):
    if distance:
        return next((j-len(w['pre']) for j,r in enumerate(w['pre'])
                     if trigger(r['x'],distance)),0)
    return 0


def describe(pt,k):
    w,c = pt['windows'][k],pt['credit'][k]
    d = pt['placements']['delivered'][k]
    f,b,h = (d[name] for name in ('far_contact','near_bounce','near_contact'))
    exit_event = next((e for e in pt['events'] if e['step']>=w['t'] and
         e['kind']=='separation' and e.get('collider')=='learner_racket'),None) if h else None
    return dict(onset=w['t'],paid=c['legal'],slow=bool(c['eligibility'].get('slow')),
                speed=-b['velocity'][1],depth=-b['ball'][1],bounce=b['step']-w['t'],
                arrival=b['time']-f['time'],contact=None if not h else h['step']-w['t'],
                post=None if not h else h['time']-b['time'],
                exit=None if not exit_event else exit_event['velocity'][1],
                offsets=[onset(w,d) for d in LEVEL])


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(__file__),Path(O.__file__),Path(T.__file__),Path(N.__file__),Path(B.__file__),
             Path(N.S.__file__),Path(B.S.__file__),B.PLAN,N.PLAN]
    rows = []
    for module in (B,N):
        report = module.ROOT/'prior.json'
        files.append(report)
        for i,h in enumerate(_read(report)['files']):
            path = module.ROOT/f'prior-{i:02}.json.gz'
            files.append(path)
            assert _hash(path)==h
            for j,pt in enumerate(_read(path)['points']):
                for k in range(1,len(pt['credit'])):
                    rows.append(dict(panel=1189 if module is B else 1187,path=str(path),i=i,j=j,k=k,
                                     launch=pt['card']['id'],**describe(pt,k)))
    _write(PLAN,dict(rows=rows,levels=LEVEL,pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
       method='All ongoing TT1189 and TT1187 responses, including every loss and slow '
       'selection. At the first public descending estimate with longitudinal '
       'velocity <= -4.4 m/s, predicted gravity bounce depth >= .65 m and '
       'y at or below -.32 m before standard onset, start the ordinary direct '
       'movement immediately. Same rule at -.40 and -.24 for dose controls. '
       'Use native branches at identical incoming flight, render the camera '
       'and read body feedback anew, then hold at expiration. Reproduce original '
       'awards and actions while the original movement is active. Snapshot and '
       'restore the same initial public memory per approach. Cases with no '
       'activation use their unchanged archive. Diagnostic after seeing historical '
       'phenotypes. TT1187 has same opening assignments and distinct partner '
       'and subsequent flights, no independent start claim. No online change.',
       gate='Require all original awards matched, at least three net saves and '
       'at most one loss for -.32 on TT1189, positive on another dose and at '
       'least one net gain in TT1187. Otherwise stop.'))
    print([(i,r['panel'],r['offsets']) for i,r in enumerate(rows) if min(r['offsets'])],flush=True)


def setup(a,pt,w,offset):
    wide,rig,stride,lo,hi = S.M.WORLD[0][1]
    a.launch(pt['shot'],card=pt['card'])
    a.partner.reset(seed=pt['card']['seed'])
    eye = O.A.roi.observer(rig,a.control_dt,False,wide)
    ref = np.asarray(_read(S.C.NEAR.source.PLAN)['ready'])
    history = []
    t = w['t']+offset
    for j in range(t):
        q = a.joints.copy()
        _,x,_,_,_ = eye.step(j,wide,q)
        history.append(dict(x=None if x is None else x.tolist(),q=q.tolist(),ref=ref.tolist()))
        u = np.asarray(pt['actions'][j])
        end,cap,_ = O.advance(a,u)
        assert not cap and not end
        ref = np.clip(ref+stride*u,lo,hi)
    return O.save(a),deepcopy(eye.base,{id(rig):rig}),deepcopy(eye.camera.prior),ref,history[-14:]


def branch(a,m,state,pt,r,offset,mem):
    w = pt['windows'][r['k']]
    start = min(r['offsets'])
    wide,rig,stride,lo,hi = S.M.WORLD[0][1]
    saved,vision,cam,ref,pre = state
    O.load(a,saved)
    eye = O.A.roi.observer(rig,a.control_dt,False,wide)
    eye.base = deepcopy(vision,{id(rig):rig})
    eye.camera.prior = deepcopy(cam)
    prev = np.array(pre[-1]['q'])
    tape,observed = [],[]
    active = True
    for clock in range(start,170):
        j = clock-offset
        q = a.joints.copy()
        if active:
            _,x,_,_,_ = eye.step(w['t']+clock,wide,q)
            packet = dict(x=None if x is None else x.tolist(),q=q.tolist(),ref=ref.tolist())
            if j<=0:
                assert packet==(w['pre'][clock] if clock<0 else w['ticks'][0])
            if j==0:
                m.pre = (pre+observed)[-14:]
                move = T.Select(m,mem)
            if j<0:
                u = np.asarray(pt['actions'][w['t']+clock])
            else:
                if x is not None and x[4]>.85:
                    active = False
                u = move.step(j,x,q,prev,ref,m.limits) if active else np.zeros(6)
                if not offset and j<len(w['ticks']):
                    assert u.tolist()==pt['actions'][w['t']+clock]
            observed.append(packet)
        else:
            u = np.zeros(6)
        tape.append(u.tolist())
        end,cap,info = O.advance(a,u)
        assert not cap
        ref = np.clip(ref+stride*u,lo,hi)
        prev = q
        if end or any(e['kind']=='legal_return' and e['side']==1 for e in info['events']):
            break
    k = r['k']
    offers = O.rally_outcomes(a.events)
    assert len(offers)==k+1 and offers[-1]['reward'] is not None
    d = a.point_placements()['delivered'][k]
    arrival = O.A.receipts.arrival(a.events,d)
    assert arrival==O.A.receipts.arrival(pt['events'],pt['placements']['delivered'][k])
    h = d['near_contact']
    exit_event = next((e for e in a.events if e['step']>=w['t']+start and
                  e['kind']=='separation' and e.get('collider')=='learner_racket'),None)
    legal = offers[-1]['legal']
    assert offset or legal==r['paid']
    return dict(offset=offset,legal=legal,contact=None if not h else h['step']-w['t'],
                exit=None if not exit_event else exit_event['velocity'][1],
                events=digest_json(a.events),tape=tape,observed=observed)


def path(i):
    return ROOT/f'case-{i:02}.json.gz'


def run():
    cfg = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in cfg['pins'].items())
    S.C.worker([2])
    a = S.M.WORLD[0][0]
    a.max_steps = 1000000
    m = T.motor('prior')
    for i,r in enumerate(cfg['rows']):
        if min(r['offsets'])==0 or path(i).exists():
            continue
        begin = process_time()
        g = _read(Path(r['path']))
        pt = g['points'][r['j']]
        w = pt['windows'][r['k']]
        mem = T.Memory('carry',g['start'])
        for earlier in g['points'][:r['j']]:
            for c in earlier['credit']:
                mem.update(c['eligibility'],c['legal'])
        for c in pt['credit'][:r['k']]:
            mem.update(c['eligibility'],c['legal'])
        assert digest_json(mem.state())==w['memory']
        partner = B.S if r['panel']==1189 else N.S
        with T.course(a),partner.enabled(a),S.C.NEAR.local.partner.enabled([]):
            state = setup(a,pt,w,min(r['offsets']))
            data = [branch(a,m,state,pt,r,h,mem) for h in dict.fromkeys(r['offsets'])]
        s = dict(protocol=_hash(PLAN),row=i,results=data,cpu=process_time()-begin)
        _write(path(i),s)
        print(i,[z['offset'] for z in data],[z['legal'] for z in data],round(s['cpu'],2),flush=True)
    report()


def report():
    cfg = _read(PLAN)
    files,records,cpu = {},[],0.
    for i,r in enumerate(cfg['rows']):
        if min(r['offsets'])<0:
            z = _read(path(i))
            assert z['protocol']==_hash(PLAN) and z['row']==i
            files[path(i).name] = _hash(path(i))
            cpu += z['cpu']
            scores = {v['offset']:v['legal'] for v in z['results']}
            y = [scores[h] for h in r['offsets']]
        else:
            y = [r['paid']]*len(LEVEL)
        assert y[0]==r['paid']
        records.append(y)
    results = []
    for panel in (1189,1187):
        rows = [r for r in cfg['rows'] if r['panel']==panel]
        y = np.array([a for a,r in zip(records,cfg['rows']) if r['panel']==panel])
        post = np.array([r['post'] if r['post'] is not None else np.inf for r in rows])
        short = post<.15
        fast = np.array([r['speed']>=4. for r in rows])
        deep = np.array([r['depth']>=.75 for r in rows])
        group = {}
        for name,idx in [('all',np.ones(len(y),bool)),('fast',fast),('deep',deep),
                         ('fast_deep',fast&deep),('under150ms',short)]:
            group[name] = [int(idx.sum()),int(y[idx,0].sum())]
        g = dict(panel=panel,groups=group,touched=int(np.isfinite(post).sum()),
                 active=(np.array([r['offsets'] for r in rows])!=0).sum(0).tolist(),
                 legal=y.sum(0).tolist(),gains=(y&~y[:,:1]).sum(0).tolist(),
                 losses=(~y&y[:,:1]).sum(0).tolist())
        print(g)
        results.append(g)
    x,y = results
    ok = (x['legal'][2]-x['legal'][0]>=3 and x['losses'][2]<=1
          and max(x['legal'][1::2])>x['legal'][0] and y['legal'][2]>y['legal'][0])
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),files=files,records=records,
                                   results=results,cpu=cpu,advance=ok))


if __name__=='__main__':
    for mode in sys.argv[1:]:
        globals()[mode]()
