"""Compare matched first drops after measuring gravity from the wrist."""
from pathlib import Path
from statistics import mean
from types import SimpleNamespace
from unittest.mock import patch
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2202_first_descent as D, tt2201_component_audit as A
from .tt4_transfer_trial import _hash,_read,_write

C,E,H = D.C,D.E,D.H
T = E.T
ROOT = Path('artifacts/tt2203_descent_audit')
RISES = ROOT/'rises.json'


def run(slot):
    ROOT.mkdir(exist_ok=True)
    files = [Path(__file__),Path(D.__file__),Path(H.__file__),D.PLAN]
    rows = []
    with (E.J.G.longer_neck(),patch.object(E.B.board,'drawing',E.H.B.drawing),
          E.B.env(int(slot)) as (venue,hw),E.B.board.builder(E.B.SPEC),
          patch.object(E.D,'PROFILES',D.PROFILES)):
        for seed,k in D.JOBS:
            w = E.D.make_world(k,view='wrist')
            try:
                E.A.X.U.configure(w,venue)
                path = D.ROOT/f'{k}-early.json.gz'
                files.append(path)
                t = _read(path)['trial']
                assert t['seed']==seed
                rows.append(dict(key=k,**H.replay(w,t)))
            finally:
                w.close()
    _write(RISES,dict(pins={str(f):_hash(f) for f in files},rows=rows))


def grade(t,r):
    awards = [e for e in t['events'] if e['kind']=='bounce']
    assert len(awards)==t['score']
    n = next((j for j,e in enumerate(awards) if e['index']!=j+1),len(awards))
    assert r['awarded']==bool(n)
    if n:
        assert abs(1000*awards[0]['rise']-r['rise_mm'])<1.e-7
    return dict(count=n,reason=t['reason'],rise=r['rise_mm'],ticks=t['ticks'])


def report():
    p = _read(D.PLAN)
    data = _read(RISES)
    for obj in (p,data):
        assert all(_hash(Path(f))==v for f,v in obj['pins'].items())
    nominal = T.F.audit.survey(_read(T.F.ROOT/'survey.json'))
    lens = T.F.calibrate()['checkpoint']
    files = [RISES,H.ROOT/'summary.json',A.RISES,D.PLAN]
    reset = {r['key']:r for f in files[1:3] for r in _read(f)['rows'] if r['role']=='reset'}
    rows = []
    for (seed,k),h in zip(D.JOBS,data['rows'],strict=True):
        path = D.ROOT/f'{k}-early.json.gz'
        files.extend([path,D.baseline(k)])
        d,b = _read(path),_read(D.baseline(k))
        assert d['protocol']==_hash(D.PLAN) and d['role']=='early' and d['game'] is None
        assert d['before']==b['before'] and d['before']['table']==d['after']['table']
        t,u,proof = d['trial'],b['trial'],d['proof']
        assert k==h['key'] and t['seed']==u['seed']==seed and t['view']=='wrist'
        assert t['physics']==u['physics']==p['physics'][k]
        assert t['ticks']==len(d['history'])<=270 and (t['reason'] or t['ticks']==270)
        assert proof['gap']>0 and proof['trace']==t['motor']['goals_and_force_sha256']
        assert [e['index'] for e in t['events'] if e['kind']=='bounce']==[j for j,v in proof['verified']]
        actor = D.player(nominal,np.array(d['limits']),lens,'motor')
        assert actor.bounce.state()==d['before']['bounce']
        actor.begin('bounce')
        for (obs,q,ref,x),action in zip(d['history'],t['actions'],strict=True):
            sight = None if obs is None else SimpleNamespace(center=np.asarray(obs[:2]),radius=obs[2])
            assert actor.command(sight,np.asarray(q),np.asarray(ref),obs).tolist()==action
            assert actor.history[-1][-1]==x
        assert actor.bounce.state()==d['changed']['bounce']==d['after']['bounce']
        j,g,estimate = actor.bounce.early
        assert t['actions'][:j]==u['actions'][:j] and d['history'][:j+1]==b['history'][:j+1]
        track = [v[-1][2] for v in d['history'][j-3:j+1]]
        assert abs(-np.diff(track,n=2).mean()*3600-g)<1.e-7
        hit = next(e['step'] for e in t['events'] if e['kind']=='contact')
        change = next(i for i,(v,w) in enumerate(zip(t['actions'],u['actions'])) if v!=w)
        assert j<=change<hit
        rows.append(dict(key=k,j=j,change=change,lead=hit-j,g=g,estimate=estimate,
            gravity=9.81*t['physics']['gravity'],early=grade(t,h),reset=grade(u,reset[k])))
    def stats(m):
        return dict(ten=[sum(r[m]['count']>=10 for r in part) for part in (rows[:4],rows[4:])],
            cap=sum(r[m]['reason'] is None for r in rows),
            mae=mean(abs(r[m]['rise']-120) for r in rows),
            gravity=mean(abs((r['estimate'] if m=='early' else 9.81)-r['gravity']) for r in rows))
    a,b = stats('early'),stats('reset')
    passed = (a['mae']<b['mae'] and sum(a['ten'])>sum(b['ten']) and a['cap']>=b['cap']
              and all(v>=w for v,w in zip(a['ten'],b['ten'],strict=True)))
    return dict(pins={str(f):_hash(f) for f in files},rows=rows,early=a,reset=b,passed=passed)


if __name__=='__main__':
    if sys.argv[1]=='run':
        run(sys.argv[2])
    s = report()
    _write(ROOT/'summary.json',s)
    print(s['early'],s['reset'],s['passed'])
