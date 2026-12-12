"""Give the TT994 player its predecessor's TT888 adjustment on every ordinary finish."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys

from . import tt888_direct_credit as B, tt1582_opening_witness as W
from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path('artifacts/tt1610_restore_readout')
PLAN = ROOT/'protocol.json'
SCREEN = ROOT/'screen.json'
R,T,Q,M = W.R,W.T,W.Q,W.M
ROLES = ('prior','restored','archive_prior','archive_restored')


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    s = _read(W.OUT)
    assert s['screen']==_hash(Q.SCREEN)
    files = [Path(__file__),W.D.PLAN,W.OUT,Q.SCREEN,M.BASE,B.PRIOR,B.PLAN]
    files.extend(Path(mod.__file__) for mod in (B,B.K,B.W,B.N,W,Q,M,T,T.Y,T.G,T.G.E,
                                                T.G.E.X.M,R,R.O,M.N))
    files.extend(Path(r['f']) for r in s['rows'])
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        source=_hash(W.OUT),roles=ROLES,rule=_read(B.PRIOR)['rule'],
        method='All 124 TT1580 openings. Primary comparison uses the same frozen TT994 '
        'prior endpoint at every decision on every panel. Construct TT994 prior normally '
        'or substitute the TT888 direct motor at the TT872 carry factory, keeping TT994 '
        'skills, public inputs and ordinary timing. No TT1001 or unusual actions. '
        'Use the original TT886 rule without conditions on roster or launch. Recheck '
        'both with the TT1580 starting memories to isolate any memory dependence. '
        'Use archived public packets only until the first command difference. '
        'Reconstruct native prefixes and rerun changed movements with live cameras. '
        'Check TT892 action and command recovery. Historical after inspecting losses.',
        gate='Require both TT892 opening wins on 8867 and 12156 restored from faults '
        'and no displaced prior wins in any group. Check losses vs the rapid archive '
        'separately. No game or qualification claims.'))


def restored(rule):
    """Change only the constructor that supplies TT994's ordinary motor and left wing."""
    def motor(role):
        assert role=='carry'
        return B.Motor(rule)
    with patch.object(T.G.E,'motor',motor):
        m = T.motor('prior')
    assert type(m) is B.Motor and m.combined and m.early is not None
    return m


def players(rule):
    prior = T.motor('prior')
    assert type(prior) is B.Motor.__bases__[0]
    return prior,restored(rule)


def probes(models,state,g):
    for mem in (T.Memory('carry',state),Q.memory(g)):
        for m in models:
            yield m,mem


def inspect(models,state,g,r):
    p = M.opening(g)
    w = p['windows'][0]
    old = p['actions'][w['t']:w['t']+len(w['ticks'])]
    variants = []
    for m,mem in probes(models,state,g):
        actions,note = M.inspect(m,mem,w)
        diff = Q.first(old,actions)
        # A note at +10 depends on the current packet. A divergence earlier
        # than that requires fresh inputs before any TT888 choice can be read.
        adjust = (note or {}).get('adjust') if diff is None or diff>=10 else None
        variants.append(dict(first=diff,adjust=adjust))
    assert variants[2]['first']==r['first_prior']
    return dict(slot=r['slot'],panel=r['panel'],launch=r['launch'],variants=variants,
                original=(p['credit'][0]['eligibility'] or {}).get('adjust'))


def screen(slot):
    start = process_time()
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    R.S.C.worker([int(slot)])
    a = R.S.M.WORLD[0][0]
    models = players(p['rule'])
    state = _read(M.BASE)['end']
    with T.course(a):
        rows = [inspect(models,state,_read(Path(r['f'])),r) for r in _read(W.OUT)['rows']]
    _write(SCREEN,dict(protocol=_hash(PLAN),rows=rows,cpu=process_time()-start))
    print([(r['panel'],r['launch'],[v['first'] for v in r['variants']])
            for r in rows if any(v['first'] is not None for v in r['variants'])])


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
