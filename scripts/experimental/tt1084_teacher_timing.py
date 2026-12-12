"""Diagnose which parts of earlier successful TT1036 interventions carried their effect."""
from pathlib import Path
import sys
from time import process_time

import numpy as np

from . import tt1082_capture_policy as P
from .tt4_transfer_trial import _read, _write, _hash

A,X,L = P.A,P.X,P.L
ROOT = Path('artifacts/tt1084_teacher_timing')
PLAN = ROOT/'protocol.json'
OUT = ROOT/'timing.npz'
ROLES = ('original','teacher','early_four','late_all','late_ten','late_basis','early_and_basis')


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(__file__),Path(P.__file__),P.PLAN,P.OUT,A.PLAN,A.DATA,L.PLAN,L.CASE,
             X.B.ROWS,X.B.PLAN,X.B.ROOT/'summary.json']
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        roles=ROLES,method='Diagnostic after TT1082. All TT1036 successful teacher edits '
        'on the same TT969 archived failures eligible at +10. Compare first four '
        'controls only, tail only, ten controls of tail only, least-squares projection '
        'of those ten drive differences into the five calibrated TT1080 directions, '
        'and projection plus first four. Use the historical drive everywhere else. '
        'Score in TT951 from +6, measure translation sensitivity with TT1040. '
        'The teacher consumes outcomes and the original tail is historical, so '
        'these actions cannot be used by a player. Removing a prefix changes the '
        'feedback state too. This diagnoses these specific edits, not reachability.',
        gate='Require exact replay of the originals and teacher wins. If removing '
        'the first four commands destroys at least half the wins, favor earlier '
        'practice. Otherwise check the drop at the five-direction projection.'))


def decompose(before,after,basis):
    delta = after-before
    early,late,ten,small = np.zeros((4,32,5))
    early[:4] = delta[:4]
    late[4:] = delta[4:]
    ten[4:14] = delta[4:14]
    mat = np.asarray(basis).reshape(5,50).T
    projection = mat@np.linalg.lstsq(mat,delta[4:14].ravel(),rcond=1.e-8)[0]
    small[4:14] = projection.reshape(10,5)
    return np.stack([before,after,before+early,before+late,before+ten,before+small,before+early+small])


def run():
    assert all(_hash(Path(k))==v for k,v in _read(PLAN)['pins'].items())
    begin = process_time()
    d = L.data()
    rows = {r['i']:r for r in _read(X.B.ROWS)['rows'] if r['solved']}
    a = X.F._world(0)
    cuts,packets,sources = X.F._tt991_cuts(),A.games(A.T),A.featuresources()
    with np.load(A.F.FIXTURE) as f:
        prior = f['prior']
    X.compiled()
    result = []
    with X.F.H.U.Y.course(a),X.F.H.S.C.NEAR.local.partner.enabled([]):
        env = X.F._env(a)
        for k,i in enumerate(d['index']):
            if i not in rows:
                continue
            assert not d['paid'][k] and rows[i]['launch']==d['launch'][k]
            key,_ = sources[i]
            before,after = (np.asarray(rows[i]['history'][j]['drive']) for j in (0,-1))
            np.testing.assert_array_equal(before,prior[i])
            motions = decompose(before,after,packets[key]['basis'])
            cuts[i].restore(a)
            y = X.reference(env,cuts[i].args,motions,np.zeros(2))['legal']
            screen = X.measure(env,cuts[i].args,motions,d['xy'])[:,:,0]>0
            result.append(dict(index=i,legal=y,screen=screen,covered=d['center'][k].any()))
    outputs = {k:np.stack([r[k] for r in result]) for k in result[0]}
    y = outputs['legal']
    assert not y[:,0].any() and y[:,1].all()
    np.savez_compressed(OUT,**outputs)
    uncovered = ~outputs['covered']
    summary = dict(protocol=_hash(PLAN),data=_hash(OUT),cases=len(y),roles=ROLES,
                   wins=y.sum(0).tolist(),capture=outputs['screen'].sum((0,2)).tolist(),
                   uncovered=outputs['index'][uncovered].tolist(),
                   uncovered_wins=y[uncovered].sum(0).tolist(),
                   prefer_early=bool(y[:,3].sum()<=len(y)/2),cpu=process_time()-begin)
    print(summary)
    _write(ROOT/'summary.json',summary)


if __name__=='__main__':
    for mode in sys.argv[1:]:
        globals()[mode]()
