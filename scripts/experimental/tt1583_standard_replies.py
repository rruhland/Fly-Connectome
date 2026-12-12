"""Supplemental retention probe after the standard opening gate never fired."""
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch

from . import tt1582_opening_witness as W
from .tt4_transfer_trial import _hash, _read, _write

Q, R, T, M = W.Q, W.R, W.T, W.M
ROOT = W.D.ROOT
PLAN = ROOT/'replies.json'
RECEIPT = ROOT/'retention.json'


def design():
    assert not PLAN.exists() and not _read(W.OUT)['groups']['standard']['active']
    files = [Path(__file__),Path(W.__file__),W.OUT,Q.SCREEN,W.D.PLAN]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='Separate TT478 retention diagnostic after no opening activations. '
        'Screen all later deliveries on TT872 and TT892 by archived +6 optics. '
        'Allow the ordinary TT994 motor to choose directly at +10. Require identical '
        'commands to that point. Take four shortest activated prefixes at most 400 '
        'controls from point launch and at most one per game. Use existing motor '
        'and memory updates from observed credits. Native matched checks on selected '
        'shots only. Never rank by outcome or replace a failed case. No gate change.'))


def before(c):
    if c is None:
        return False
    key = T.U.H.view(c)
    return key is not None


def screen(a,m):
    candidates = []
    count = outside = early = 0
    with T.course(a):
        for r in _read(W.OUT)['rows']:
            if r['group']!='standard':
                continue
            g = _read(Path(r['f']))
            mem = Q.memory(g)
            for j,p in enumerate(g['points']):
                for k,(w,credit) in enumerate(zip(p['windows'],p['credit'],strict=True)):
                    if k:
                        count += 1
                    if k and len(w['ticks'])>10 and before(w['ticks'][6]['x']):
                        key = T.U.H.view(w['ticks'][6]['x'])/T.U.R.SCALE[:6]
                        if m.distance(key)>1.:
                            outside += 1
                            state = mem.state()
                            observed = {k:state[k] for k in g['start']}
                            assert R.digest_json(observed)==w['memory']
                            u,n = M.inspect(m,mem,w)
                            diff = Q.first(p['actions'][w['t']:w['t']+len(u)],u)
                            if diff is not None and diff<10:
                                early += 1
                            elif ((n or {}).get('reflex') or {}).get('offered'):
                                with patch.object(m,'mode','unusual'):
                                    v,check = M.inspect(m,mem,w)
                                assert check['reflex']['action']==1
                                candidates.append(dict(panel=r['panel'],slot=r['slot'],f=r['f'],
                                    launch=p['card']['id'],point=j,leg=k,t=w['t'],first_prior=diff,
                                    first_unusual=Q.first(u,v),ratio=n['reflex']['ratio']))
                    mem.update(credit['eligibility'],credit['legal'])
    selected = []
    for r in sorted(candidates,key=lambda x:x['t']):
        if r['t']<=400 and r['f'] not in {v['f'] for v in selected}:
            selected.append(r)
            if len(selected)==4:
                break
    return dict(count=count,outside=outside,early=early,candidates=candidates,selected=selected)


def run(slot):
    start = process_time()
    assert all(_hash(Path(f))==h for f,h in _read(PLAN)['pins'].items())
    R.S.C.worker([int(slot)])
    a = R.S.M.WORLD[0][0]
    a.max_steps = 1000000
    m = T.motor('prior')
    candidates = ROOT/'candidates.json'
    if not candidates.exists():
        result = screen(a,m)
        _write(candidates,dict(protocol=_hash(PLAN),cpu=process_time()-start,**result))
    data = _read(candidates)
    assert data['protocol']==_hash(PLAN)
    print(data['count'],data['outside'],len(data['candidates']),data['selected'],flush=True)
    results = []
    for r in data['selected']:
        g = _read(Path(r['f']))
        mem = Q.memory(g)
        for j,p in enumerate(g['points']):
            stop = r['leg'] if j==r['point'] else len(p['credit'])
            for c in p['credit'][:stop]:
                mem.update(c['eligibility'],c['legal'])
            if j==r['point']:
                break
        trial = W.validate(a,m,r,g,p,r['leg'],mem)
        results.append(dict(case=r,witness=trial))
        print(r['launch'],trial['prior']['legal'],trial['unusual']['legal'],process_time()-start,flush=True)
    _write(RECEIPT,dict(candidates=_hash(candidates),rows=results,cpu=process_time()-start))


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
