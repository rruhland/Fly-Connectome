"""Isolate earlier memory on identical physical arrivals after a return to wide practice."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
from types import SimpleNamespace
import sys
import numpy as np
from . import tt925_left_revisit as G, tt895_right_rehearsal as B
from .tt4_transfer_trial import _read,_write,_hash
from .tt19_view_full_game import digest_json

S,E,P,O,W = G.S,G.E,G.P,B.O,B.W
ROOT = Path('artifacts/tt926_left_retention')
PLAN = ROOT/'protocol.json'
ROLES = ['carry','cold','locked','earlier','wins','faults','ordinary','wing']


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    s = _read(G.ROOT/'summary.json')
    assert s['advance']
    files = [Path(m.__file__) for m in (G,B,O,W,E.M,E.J.C)]
    files += [Path(__file__),G.PLAN,G.ROOT/'summary.json',G.B.F.LAST]
    pins = _read(G.PLAN)['pins']
    jobs = []
    for i,h in enumerate(s['files']):
        f = G.path(i)
        assert _hash(f)==h
        files.append(f)
        pt = _read(f)['point']
        cases = []
        for k,(w,c) in enumerate(zip(pt['windows'],pt['credit'],strict=True)):
            if W.cue(w['ticks'][0]['x']):
                cases.append(dict(parent=i,leg=k,t=w['t'],paid=c['legal'],
                    arrival=W.A.receipts.arrival(pt['events'],pt['placements']['delivered'][k])))
        if cases:
            jobs.append(cases)
    assert sum(map(len,jobs))==s['left']
    pins.update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    _write(PLAN,dict(pins=pins,roles=ROLES,jobs=jobs,
        method='At each left onset in TT925 replay the actual and opposite '
        'routing choices with the same TT888, identical timing memory at '
        'onset, cloned camera and live encoders. Check active controls and '
        'native labels and reissue each suffix. Simulate TT823 online '
        'selectors updating only on their own selected outcomes on this '
        'fixed stream. Carry uses TT892 endpoint, cold starts empty, '
        'locked preserves TT892, earlier freezes TT872, label controls '
        'remove that class from prior and new updates. Score before '
        'update. First half defined by original point index. Compare '
        'pure movement policies. No hidden state in decisions. Matched '
        'single approaches only. Counts from TT925 known.',
        gate=_read(G.PLAN)['gate']))


def trial(m,pt,c,eye,prev,ref,state,memory,wing):
    a,(wide,rig,stride,lo,hi) = S.M.WORLD[0]
    w = pt['windows'][c['leg']]
    sensor = B.clone(eye,wide,rig)
    O.load(a,state)
    mem = E.memory('carry',memory)
    original = mem.choose
    mem.choose = lambda key: dict(original(key),use=wing)
    move = E.M.Select(m,mem)
    tape = []
    active = True
    for j in range(170):
        q = a.joints.copy()
        _,x,_,_,_ = sensor.step(c['t']+j,wide,q)
        if j==0:
            assert w['ticks'][0]==dict(x=x.tolist(),q=q.tolist(),ref=ref.tolist())
        if x is not None and x[4]>.85:
            active = False
        if active:
            u = move.step(j,x,q,prev,ref,(stride,lo,hi))
            tape.append(u.tolist())
        else:
            u = np.zeros(6)
        end,cap,info = O.advance(a,u)
        assert not cap
        prev,ref = q,np.clip(ref+stride*u,lo,hi)
        if end or any(e['kind']=='legal_return' and e['side']==1 for e in info['events']):
            break
    assert move.choice['route']['use']==wing
    o = O.rally_outcomes(a.events)[c['leg']]
    digest = digest_json(a.events)
    replay = O.branch(c,state,np.array(tape))
    assert (replay['legal'],replay['ticks'],replay['events'])==(o['legal'],j+1,digest)
    return dict(tape=tape,choice=move.choice,replay=replay)


def branch(bank,pt,c,eye,prev,ref):
    m,start = bank
    a = S.M.WORLD[0][0]
    k = c['leg']
    mem = E.memory('carry',start)
    for v in pt['credit'][:k]:
        mem.update(v['eligibility'],v['legal'])
    assert digest_json(mem.state())==pt['windows'][k]['memory']
    state = O.save(a)
    rows = [trial(m,pt,c,eye,prev,ref,state,mem.state(),wing) for wing in (False,True)]
    O.load(a,state)
    orig = pt['credit'][k]['eligibility']
    base = rows[int(orig['route']['use'])]
    t = c['t']
    assert base['choice']==orig and base['replay']['legal']==c['paid']
    assert base['tape']==pt['actions'][t:t+len(base['tape'])]
    return dict(case=c,records=rows,legal=[r['replay']['legal'] for r in rows])


def path(i):
    return ROOT/f'pair-{i:02}.json.gz'


def run(slot):
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    S.C.worker([slot])
    a = S.M.WORLD[0][0]
    a.max_steps = 1000000
    m = G.Q.Motor(_read(G.PLAN)['rule'])
    with (E.context('carry'),patch.object(P,'family',G.family),patch.object(S.M.C.core,'draw',P.draw),
          patch.multiple(B,branch=branch,source=G.path)):
        for cases in p['jobs']:
            i = cases[0]['parent']
            f = path(i)
            if f.exists():
                assert _read(f)['protocol']==_hash(PLAN)
                continue
            now = process_time()
            with S.C.NEAR.local.partner.enabled([]),P.broadened(a):
                rows = B.point((m,_read(G.path(i))['start']),cases)
            _write(f,dict(protocol=_hash(PLAN),rows=rows,cpu=process_time()-now))
            print(i,[r['legal'] for r in rows],round(process_time()-now,1),flush=True)


def include(role,y):
    return not ((role=='wins' and not y) or (role=='faults' and y))


def evaluate(rows):
    old = _read(G.B.F.LAST)['end']['lessons']
    start = _read(G.PLAN)['start']['lessons']
    assert start[:len(old)]==old
    results = {}
    for role in ROLES:
        past = old if role=='earlier' else [] if role=='cold' else start
        lessons = [v for v in past if include(role,v[2])]
        mem = SimpleNamespace(role='carry',lessons=lessons)
        outcomes = []
        for r in rows:
            pred = E.M.Memory.choose(mem,np.array(r['route']['key']))
            if role=='carry':
                assert pred==r['route']
            use = (role=='wing' or (role!='ordinary' and pred['use']))
            y = r['legal'][int(use)]
            outcomes.append((use,y))
            if role in ('wins','faults','cold','carry') and include(role,y):
                lessons.append([pred['key'],int(use),int(y)])
        results[role] = dict(total=sum(y for u,y in outcomes),wing=sum(u for u,y in outcomes),
            first=sum(y for r,(u,y) in zip(rows,outcomes,strict=True) if r['case']['parent']<6),
            outcomes=outcomes)
    a = results['carry']
    no_lost = all(y or not r['legal'][0] or r['case']['leg'] for r,(_,y) in zip(rows,a['outcomes'],strict=True))
    success = (a['total']>=max(results[k]['total'] for k in ('ordinary','cold'))+2 and
               a['first']>results['cold']['first'] and no_lost)
    return dict(results=results,transfer=success,online=a['total']>results['locked']['total'],
        both=a['total']>max(results[k]['total'] for k in ('wins','faults')),
        capacity=sum(any(r['legal']) for r in rows))


def report():
    files,rows = {},[]
    cpu = 0.
    for cases in _read(PLAN)['jobs']:
        i = cases[0]['parent']
        f = path(i)
        z = _read(f)
        assert z['protocol']==_hash(PLAN)
        files[str(f)] = _hash(f)
        cpu += z['cpu']
        for r,c in zip(z['rows'],cases,strict=True):
            assert c==r['case']
            for rec,y in zip(r['records'],r['legal'],strict=True):
                assert rec['replay']['commands']==digest_json(rec['tape']) and rec['replay']['legal']==y
            route = _read(G.path(i))['point']['credit'][c['leg']]['eligibility']['route']
            assert r['legal'][int(route['use'])]==c['paid']
            rows.append(dict(case=c,legal=r['legal'],route=route))
    s = evaluate(rows)
    for k,v in s['results'].items():
        print(k,v['first'],v['total'],v['wing'])
    assert s['results']['carry']['total']==_read(G.ROOT/'summary.json')['won']
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),files=files,rows=rows,cpu=cpu,**s))


if __name__=='__main__':
    cmd = sys.argv[1]
    globals()[cmd]() if cmd in ('design','report') else run(int(sys.argv[2]))
