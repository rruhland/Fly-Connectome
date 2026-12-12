"""Transfer action credit under paired native practice on an earlier roster."""
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
import sys
import numpy as np
from . import tt886_intervention_credit as K
from .tt4_transfer_trial import _read,_write,_hash

D,W,A = K.D,K.W,K.A
ROOT = Path('artifacts/tt887_credit_transfer')
PLAN = ROOT/'protocol.json'
PRIOR = K.ROOT/'summary.json'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    prior = PRIOR
    assert _read(prior)['advance']
    files = [Path(m.__file__) for m in (K,A,K.N,D,K.E,D.X.M,W,W.L,W.V,W.V.N,W.O,K.N.B,K.N.R)]
    files += [Path(__file__),prior,PRIOR.parent/'protocol.json',D.PLAN,D.ROOT/'summary.json',A.PLAN,A.ROOT/'rows.json.gz']
    jobs = []
    p = _read(D.PLAN)
    m = D.X.M.Motor()
    for n in range(4):
        for idx,i in enumerate(D.INDICES):
            f = D.path(n,i)
            assert _read(D.ROOT/'summary.json')['files'][f.name]==_hash(f)
            files.append(f)
            z = _read(f)
            if not z['physical']:
                src = Path(p['groups'][n][i])
                assert _hash(src)==p['pins'][str(src)]
                files.append(src)
                z = _read(src)
            else:
                z = z['physical']
            for j,pt in enumerate(z['points']):
                legs = [k for k in range(len(pt['credit'])) if pt['opening_count']+k<30 and K.choose(m,pt,k)]
                if legs:
                    jobs.append(dict(file=str(f),parent=8*n+idx,point=j,legs=legs,
                        cost=pt['windows'][legs[-1]]['t']+500*len(legs)))
    assert sum(len(c['legs']) for c in jobs)==59
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        roles=K.ROLES,jobs=W.V.assign(jobs),
        method='Train on TT886 matched rewards. Continue on TT865 ordinary '
        'first thirty attempts with no change to alerts or motor. 59 alerts, '
        'nine failures known. For each matched approach try all four actions '
        'and reissue through award. Order TT865 by block and game. Compare '
        'locked (same as largest error), cold, reset each game, updating '
        'with paired gains only, losses only and both. Score before update. '
        'For losses only penalize spoiled wins without crediting saves, '
        'for gains only do the reverse. Historical practice, no later shots '
        'influenced by earlier alternates. No qualification credit.',
        gate='Seek >=3 net transfer saves, <=2 losses, no spoiled opening, '
        'positive net on at least two blocks under frozen or carry to '
        'try direct play. Require carry beats locked, cold and one-sided '
        'controls for new learning evidence. Compare carry vs cold in '
        'first half separately. Stop failed policies.'))


def source(f):
    z = _read(f)
    if f.parent==D.ROOT and f.name.startswith('carry-'):
        _,n,i = f.stem.split('.')[0].split('-')
        return z['physical'] or _read(Path(_read(D.PLAN)['groups'][int(n)][int(i)]))
    return z


def compare(records):
    previous = _read(PRIOR)
    initial = np.array(previous['scores'])
    scores = {name:initial.copy() for name in ('locked','cold','reset','gains','losses','carry')}
    scores['cold'] *= 0
    trials = []
    last = None
    for z in records:
        game = z['source']['parent']
        if last!=game:
            scores['reset'] *= 0
            last = game
        for r in z['rows']:
            role = r['role']
            y = np.array([out['legal'] for out in r['results']],int)
            change = y-y[0]
            choice = {name:K.select(s[role],role) for name,s in scores.items()}
            assert choice['locked']==role
            trials.append(dict(game=game,first=r['first'],role=role,y=y.tolist(),choice=choice))
            for name,s in scores.items():
                if name!='locked':
                    s[role] += (np.maximum(change,0) if name=='gains' else
                                np.minimum(change,0) if name=='losses' else change)
    stats = {}
    for name in scores:
        d = np.array([t['y'][t['choice'][name]]-t['y'][0] for t in trials])
        block = np.array([t['game']//8 for t in trials])
        v = [int(d[block==i].sum()) for i in range(4)]
        spoiled = sum(x<0 and t['first'] for x,t in zip(d.tolist(),trials,strict=True))
        stats[name] = dict(saved=int(sum(d>0)),lost=int(sum(d<0)),net=int(d.sum()),
            opening=spoiled,blocks=v,early=sum(v[:2]),advance=bool(d.sum()>=3 and sum(d<0)<=2
            and not spoiled and sum(q>0 for q in v)>=2))
    return trials,stats,{name:s.tolist() for name,s in scores.items()}


def report():
    files,records,rows = K.read(W.check())
    assert len(rows)==59
    trials,s,scores = compare(records)
    learning = s['carry']['advance'] and all(s['carry']['net']>v['net'] for k,v in s.items() if k!='carry')
    oracle = sum(not t['y'][0] and any(t['y']) for t in trials)
    print(s,learning,oracle)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),files=files,trials=trials,stats=s,scores=scores,
        learning=learning,oracle=oracle,cpu=sum(z['cpu'] for z in records)))


if __name__=='__main__':
    cmd = sys.argv[1]
    with (patch.multiple(W,ROOT=ROOT,PLAN=PLAN,P=SimpleNamespace(H=W.P.H,Motor=D.X.M.Motor),
                         branch=K.branch,_read=source),patch.multiple(K,ROOT=ROOT,PLAN=PLAN)):
        if cmd=='design':
            design()
        elif cmd=='report':
            report()
        else:
            W.run(int(cmd))
