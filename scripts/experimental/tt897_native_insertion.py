"""Matched real practice with TT896 insertion into the current movement predictor."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
import numpy as np
from . import tt896_right_insertion as L
from .tt4_transfer_trial import _read,_write,_hash
from .tt19_view_full_game import digest_json

B,V,H,C = L.B,L.V,L.H,L.C
W,S,O,P,R = B.W,B.S,B.O,B.P,B.R
ROOT = Path('artifacts/tt897_native_insertion')
PLAN = ROOT/'protocol.json'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    s = _read(L.ROOT/'summary.json')
    assert s['both'] and s['advance']==['all']
    files = [Path(m.__file__) for m in (L,B,V,V.A,H,C,W,S,O,P,R,R.T.X.M,W.A.roi)]
    files += [Path(__file__),L.PLAN,L.ROOT/'summary.json',B.PLAN,B.ROOT/'summary.json']
    pins = dict(_read(L.PLAN)['pins'])
    pins.update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    jobs = []
    for group in _read(B.PLAN)['jobs']:
        cs = [c for c in group if [c['parent'],c['leg']] not in s['skipped']]
        if cs:
            jobs.append(cs)
    assert sum(map(len,jobs))==17
    _write(PLAN,dict(pins=pins,roles=L.ROLES,jobs=jobs,
        method='TT896 ordinary subset, same five policies. Use TT895 '
        'shared native prefixes and separately fork optics for every '
        'movement. Evaluate direct joint readout at onset and update '
        'through +10. After visible departure or 20 controls, hold. '
        'Check old active commands until departure, actual old award '
        'and every native reissue. No slow routing in these matched '
        'ordinary trials. TT896 nominal and TT895 native results known. '
        'No fresh or sequence claims.',
        gate='For all lessons require >=3 net saves, <=1 lost win, no '
        'opening loss and more legal than permuted. Claim complementary '
        'sources only if also beating each subset. No variant selection.'))


def models():
    m = R.T.X.M.Motor()
    l = list(L.lessons(m))
    return [m,L.extend(m,[r for r in l if not r[2]]),L.extend(m,[r for r in l if r[2]]),
            L.extend(m,l),L.extend(m,l,True)]


def trial(m,pt,c,eye,prev,ref,state):
    a,(wide,rig,stride,lo,hi) = S.M.WORLD[0]
    w = pt['windows'][c['leg']]
    sensor = B.clone(eye,wide,rig)
    O.load(a,state)
    tape,history = [],[]
    active = True
    mem = V.A.C.Memory('carry')
    for j in range(170):
        q = a.joints.copy()
        _,x,_,_,_ = sensor.step(c['t']+j,wide,q)
        if x is not None and x[4]>.85:
            active = False
        if active and j<20:
            if j<=10 and x is not None and x[4]<-.85:
                d = m.policy.read(j,x)[0]
                if j==10:
                    d[10:] = m.readout(mem,x,q,prev,ref,d[10:])[0]
            u = m.actor.act('optical',d[j],q,prev,ref,(stride,lo,hi))
            history.append(dict(x=None if x is None else x.tolist(),q=q.tolist(),ref=ref.tolist()))
            tape.append(u.tolist())
        else:
            u = np.zeros(6)
        end,cap,info = O.advance(a,u)
        assert not cap
        prev,ref = q,np.clip(ref+stride*u,lo,hi)
        if end or any(e['kind']=='legal_return' and e['side']==1 for e in info['events']):
            break
    assert history[0]==w['ticks'][0]
    o = O.rally_outcomes(a.events)[c['leg']]
    digest = digest_json(a.events)
    replay = O.branch(c,state,np.array(tape))
    assert (replay['legal'],replay['ticks'],replay['events'])==(o['legal'],j+1,digest)
    return dict(tape=tape,history=history,replay=replay)


def branch(bank,pt,c,eye,prev,ref):
    a = S.M.WORLD[0][0]
    state = O.save(a)
    rows = [trial(m,pt,c,eye,prev,ref,state) for m in bank]
    O.load(a,state)
    base = rows[0]
    t = c['t']
    assert base['tape']==pt['actions'][t:t+len(base['tape'])]
    assert base['replay']['legal']==c['paid']
    return dict(case=c,records=rows,legal=[r['replay']['legal'] for r in rows])


def run(slot):
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    S.C.worker([slot])
    a = S.M.WORLD[0][0]
    a.max_steps = 1000000
    bank = models()
    with (patch.object(P,'family',R.family),patch.object(S.M.C.core,'draw',P.draw),
          patch.object(B,'branch',branch)):
        for cases in p['jobs']:
            i = cases[0]['parent']
            f = ROOT/B.path(i).name
            if f.exists():
                assert _read(f)['protocol']==_hash(PLAN)
                continue
            now = process_time()
            with S.C.NEAR.local.partner.enabled([]),P.broadened(a):
                rows = B.point(bank,cases)
            _write(f,dict(protocol=_hash(PLAN),rows=rows,cpu=process_time()-now))
            print(i,[v['legal'] for v in rows],flush=True)


def report():
    files,rows = {},[]
    cpu = 0.
    for cases in _read(PLAN)['jobs']:
        f = ROOT/B.path(cases[0]['parent']).name
        z = _read(f)
        assert z['protocol']==_hash(PLAN)
        files[f.name] = _hash(f)
        cpu += z['cpu']
        for r,c in zip(z['rows'],cases,strict=True):
            assert c==r['case'] and r['legal'][0]==c['paid']
            for b,y in zip(r['records'],r['legal'],strict=True):
                assert b['replay']['commands']==digest_json(b['tape']) and b['replay']['legal']==y
            rows.append(dict(c,legal=r['legal']))
    s = W.stats(rows)
    wins = s['legal']
    ok = wins[3]>=wins[0]+3 and s['loss'][3]<=1 and wins[3]>wins[4] and not any(
        r['leg']==0 and r['paid'] and not r['legal'][3] for r in rows)
    print(s,ok)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),files=files,rows=rows,stats=s,cpu=cpu,
        advance=ok,both=ok and wins[3]>max(wins[1:3])))


if __name__=='__main__':
    cmd = sys.argv[1]
    globals()[cmd]() if cmd in ('design','report') else run(int(cmd))
