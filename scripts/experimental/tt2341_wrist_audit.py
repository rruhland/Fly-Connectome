"""Measure wrist error on common frames. Reissue commands and score native flights."""
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

if __name__=='__main__':
    sys.setrecursionlimit(5000)

import numpy as np
from . import tt2340_wrist_drops as W, tt2203_descent_audit as A
from .tt4_transfer_trial import _read,_write,_hash

D,E = W.D,W.E
ROOT = Path('artifacts/tt2341_wrist_audit')
LENSES = ('reset','cross')


def source(k,role):
    return D.baseline(k) if role=='reset' else W.ROOT/f'{k}-cross.json.gz'


def replay(w,t):
    w.reset(t['seed'])
    a = w.arena
    truth,heights = [],[]
    original = a._contacts
    def record(incoming):
        original(incoming)
        if a.contacts==1:
            heights.append(float(a.ball[2]))
    with patch.object(a,'_contacts',record):
        for j,u in enumerate(t['actions']):
            truth.append(a.ball.copy())
            if w.step(u):
                assert j+1==t['ticks']
    out = w.record()
    assert all(out[k]==t[k] for k in t.keys()-{'observed','rgb_sha256'})
    start = next(e for e in t['events'] if e['kind']=='contact')
    assert heights[-1]<max(heights)
    rise = (max(heights)-start['impact'][2])*1000
    first = any(e['kind']=='bounce' and e['index']==1 for e in t['events'])
    return np.array(truth),A.grade(t,dict(rise_mm=rise,awarded=first))


def command(actor,row):
    obs,q,ref,_ = row
    sight = None if obs is None else SimpleNamespace(center=np.asarray(obs[:2]),radius=obs[2])
    return actor.command(sight,np.asarray(q),np.asarray(ref),obs).tolist()


def verify(d,actor):
    t,proof = d['trial'],d['proof']
    assert d['game'] is None and t['view']=='wrist'
    assert d['before']['table']==d['changed']['table']==d['after']['table']
    assert d['before']['bounce']==actor.bounce.state()
    assert t['ticks']==len(d['history'])<=270 and (t['reason'] or t['ticks']==270)
    assert proof['gap']>0 and proof['trace']==t['motor']['goals_and_force_sha256']
    assert [e['index'] for e in t['events'] if e['kind']=='bounce']==[j for j,v in proof['verified']]
    actor.begin('bounce')
    forecasts = []
    b = actor.bounce
    for row,u in zip(d['history'],t['actions'],strict=True):
        assert command(actor,row)==u and actor.history[-1]==row
        forecasts.append(None if b.last is None else float(b.last[1][1]-b.memory[-1][1]))
    assert b.state()==d['changed']['bounce']==d['after']['bounce']
    return forecasts


def check(p):
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())


def cameras():
    F = E.T.F
    return F.audit.survey(_read(F.ROOT/'survey.json')),dict(
        reset=F.calibrate()['checkpoint'],cross=_read(W.X.FIT))


def evaluate(d,nominal,lenses,truth,grade):
    role = d['role']
    limits = np.array(d['limits'])
    actors = {k:D.X.player(nominal,limits,l,'motor') for k,l in lenses.items()}
    forecast = verify(d,actors[role])
    other = actors[next(k for k in lenses if k!=role)]
    other.begin('bounce')
    for row in d['history']:
        command(other,row)
    errors = {}
    for k,a in actors.items():
        assert len(truth)==len(a.history)
        assert all((v[-1] is None)==(u[-1] is None) for u,v in zip(d['history'],a.history,strict=True))
        errors[k] = [float(1000*np.linalg.norm(x[:3]-v)) for (*_,x),v in zip(a.history,truth,strict=True)
                     if x is not None]
    events = d['trial']['events']
    depth = []
    for e in events:
        if e['kind']=='contact' or e.get('collider')=='learner_handle':
            j = e['step']
            depth.append(dict(step=j,handle=e['kind']!='contact',
                actual_mm=1000*(e['impact'][1]-e['center'][1]) if e['kind']=='contact' else None,
                forecast_mm=[None if j<n or forecast[j-n] is None else 1000*forecast[j-n]
                             for n in (10,8,6,4,2)]))
    return dict(**grade,depth=depth,frames=len(errors[role]),
                mm={k:float(np.mean(v)) for k,v in errors.items()})


def run(slot):
    ROOT.mkdir(exist_ok=True)
    p = _read(W.PLAN)
    check(p)
    files = [Path(__file__),Path(A.__file__),W.PLAN]
    nominal,lenses = cameras()
    rows = []
    with (E.J.G.longer_neck(),patch.object(E.B.board,'drawing',E.H.B.drawing),
          E.B.env(int(slot)) as (venue,hw),E.B.board.builder(E.B.SPEC),
          patch.object(E.D,'PROFILES',D.PROFILES)):
        for seed,k in D.JOBS:
            w = E.D.make_world(k,view='wrist')
            try:
                E.A.X.U.configure(w,venue)
                before = _read(D.baseline(k))['before']
                for role in LENSES:
                    path = source(k,role)
                    files.append(path)
                    d = _read(path)
                    t = d['trial']
                    assert d['role']==role and d['before']==before
                    if role=='cross':
                        assert d['protocol']==_hash(W.PLAN)
                    assert t['seed']==seed and t['physics']==p['physics'][k]
                    r = evaluate(d,nominal,lenses,*replay(w,t))
                    rows.append(dict(key=k,role=role,**r))
                    print(k,role,r['count'],r['mm'],r['depth'][-1] if r['reason'] else '',flush=True)
            finally:
                w.close()
    _write(ROOT/'summary.json',dict(pins=W.pins(files),rows=rows,**stats(rows)))


def stats(rows):
    scores = {}
    n = sum(r['frames'] for r in rows)
    for k in LENSES:
        group = [r for r in rows if r['role']==k]
        scores[k] = dict(ten=sum(r['count']>=10 for r in group),
                         cap=sum(r['reason'] is None for r in group),
                         mm=sum(r['mm'][k]*r['frames'] for r in rows)/n)
    a,b = scores.values()
    passed = b['mm']<a['mm'] and b['ten']>a['ten'] and b['cap']>=a['cap']
    return dict(scores=scores,frames=n,passed=passed)


if __name__=='__main__':
    run(sys.argv[1])
