"""Which parts of two teachers' drive changes carry over to another opening?"""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
import numpy as np
from . import tt855_reissue as R
from .tt4_transfer_trial import _read,_write,_hash

T,S,O,A = R.T,R.S,R.O,R.A
ROOT = Path('artifacts/tt857_lesson_exchange')
PLAN = ROOT/'protocol.json'
CUTS = (-8,0,6,10)


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    s = _read(T.ROOT/'summary.json')
    assert s['wins']==[0,0,3,4]
    files = [Path(v.__file__) for v in (R,T,S,O,A)]
    files += [Path(__file__),T.ROOT/'verified.json',T.PLAN,T.ROOT/'summary.json']
    for i in (2,3):
        f = T.ROOT/f'probe-{i:02}.json.gz'
        files.extend([f,Path(_read(f)['case']['origin'])])
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='Two TT855 openings with legal strokes. Represent each as '
        'an additive change to the rate commands of the original arm. '
        'Retain the prior commands until cue minus eight, cue, cue plus six '
        'or cue plus ten and then substitute those changes. Replay the '
        'same lesson on its own case and transfer to the opposite case. '
        'At most 32 commands from minus eight, after both expected contacts. '
        'Target baseline commands are supplied even if a variant would change '
        'future observations. Hindsight authority check only. Full launch '
        'reissue twice for each, strict incoming hash. No change of score.',
        gate='If all own full commands retained, test transfer learning only '
        'when both cases receive at least one correction from the opposite '
        'case at a common time. Prefer latest. Separately report when the '
        'particular coached solution first needs to differ for each case.'))


def bank(i):
    z = _read(T.ROOT/f'probe-{i:02}.json.gz')
    c = z['case']
    p = _read(Path(c['origin']))['points'][c['point']]
    old = np.array(p['actions'][c['t']:c['t']+32])
    assert old.shape==(32,6)
    out = []
    for v in z['moves']:
        if v['actual']['legal']:
            u = np.array(v['tape'][:32])
            assert u.shape==old.shape
            out.append((u-old,u))
    return c,old,out


def issue(old,change,cut):
    u = old.copy()
    j = cut+8
    u[j:] = np.clip(old[j:]+change[j:],-.8,.8)
    assert np.max(abs(u[:,5]))<1.e-12
    u[:,5] = 0.
    return u


def run():
    assert all(_hash(Path(k))==v for k,v in _read(PLAN)['pins'].items())
    S.C.worker([0])
    S.M.WORLD[0][0].max_steps = 1000000
    t = process_time()
    examples = [bank(i) for i in (2,3)]
    counts = np.zeros((2,2,len(CUTS)),int)
    rows = []
    with patch.object(S.M.C.core,'draw',A.DRAW):
        for dst,(c,old,_) in enumerate(examples):
            for src,(_,_,deltas) in enumerate(examples):
                for idx,(change,exact) in enumerate(deltas):
                    for j,cut in enumerate(CUTS):
                        u = issue(old,change,cut)
                        if src==dst:
                            # Avoid rounding a known command on subtraction then addition.
                            np.testing.assert_allclose(u[cut+8:],exact[cut+8:],atol=1.e-14)
                            u[cut+8:] = exact[cut+8:]
                        a = R.branch(c,None,u)
                        assert a==R.branch(c,None,u)
                        counts[dst,src,j] += a['legal']
                        rows.append(dict(dst=dst,src=src,idx=idx,cut=cut,actual=a))
            print(dst,counts[dst],flush=True)
    good = (counts[0,1]>0)&(counts[1,0]>0)
    choice = max(np.array(CUTS)[good].tolist(),default=None) if counts[0,0,0]+counts[1,1,0]==7 else None
    print(counts.tolist(),choice)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),counts=counts.tolist(),rows=rows,
                                   choice=choice,cpu=process_time()-t))


if __name__=='__main__':
    globals()[sys.argv[1]]()
