"""Can local spatial extrapolation reach the outer edge of a learned movement?"""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import tt911_left_feedback as Z
from .tt4_transfer_trial import _read,_write,_hash

H,Q,U = Z.H,Z.Q,Z.U
W = Q.E.W
ROOT = Path('artifacts/tt912_wing_extrapolation')
PLAN = ROOT/'protocol.json'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    p = _read(Z.PLAN)
    files = [Path(__file__),Path(Z.__file__),Z.PLAN,Z.ROOT/'summary.json',
             W.PLAN,Path(W.B.B.Q.__file__),Path(W.B.__file__)]
    p['pins'].update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    _write(PLAN,dict(pins=p['pins'],groups=p['groups'],
        method='At each TT822 specialist observation use the same nine '
        'successful movement demonstrations, original phase registration '
        'and normalized optical weights. Replace the convex combination '
        'with a local affine fit in signed lateral distance only, using '
        'the TT766 ridge of .025 in TT822 feature units. Other features '
        'still enter similarity. Reverse spatial slope for control. No '
        'TT888 readout. Rehearse prompted movement from onset, using '
        'TT911 roster and grader. Historical results already inspected.',
        gate='Require at least four additional wins, gains on two panels, '
        'at most two spoiled successes and better than reverse. Stop local '
        'spatial extrapolation otherwise.'))


def read(wing,j,x):
    weights,lag = wing.weights(j,x)
    sample = j+np.clip(lag,-2.5,2.5)[:,None]+np.arange(14)
    d = W.B.B.Q.sample(wing.drives,sample)
    delta = wing.views[:,j,1]-W.key(x)[1]
    mean = weights@delta
    dev = delta-mean
    slope = (weights*dev)/(.025+weights@np.square(dev))
    return np.einsum('ri,ijk->rjk',np.stack([weights,weights-mean*slope,weights+mean*slope]),d)


def run():
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    now = process_time()
    H.motor = m = Q.Motor(_read(Q.PRIOR)['rule'])
    U.E.F.compiled()
    U.init()
    rows = []
    for (r,h),base in zip(Z.samples(p['groups']),_read(Z.ROOT/'summary.json')['rows'],strict=True):
        assert all(r[k]==base[k] for k in r)
        seq = [read(m.wing,j,v['x']) for j,v in enumerate(h[14:])]
        grades = []
        for i in range(3):
            body = H.prepare(h,np.stack([s[i,0] for s in seq[:10]]))
            grades.append(H.grades(body,[seq[10][i,:10]])[0].tolist())
        legal = [bool(a[1]) for a in grades]
        assert legal[0]==base['legal'][0]
        rows.append(dict(r,legal=legal,grades=grades))
    s = Z.stats(rows)
    print(s)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),rows=rows,stats=s,cpu=process_time()-now))


if __name__=='__main__':
    globals()[sys.argv[1]]()
