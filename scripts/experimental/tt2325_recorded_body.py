"""Read fault quality using only packets already logged during live play."""
from pathlib import Path
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2324_feedback_audit as A
from .tt4_transfer_trial import _read,_write,_hash

H,B,G,S = A.H,A.B,A.G,A.S
ROOT = Path('artifacts/tt2325_recorded_body')
PLAN = ROOT/'protocol.json'
DATA = ROOT/'log.json'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(__file__),Path(A.__file__),A.ROOT/'summary.json',G.PLAN,G.DATA,B.V.DATA]
    _write(PLAN,dict(pins={**_read(H.PLAN)['pins'],**S.W.T.G.B.A.pins(files)},
        method='Evaluate the frozen TT2322 score on the actual single-attempt '
        'public logs of the original TT2280 and TT2290 rapid lows and TT2102 '
        'depth alerts. Reconstruct the command input from the next public '
        'reference, observed q from the same tick and expected strike from '
        'onset only. Use observed outgoing grade first when present in hybrid. '
        'Missing inputs tie. No future signals are used for action choice. '
        'Teacher contact and TT1550 labels for evaluation only. Separate '
        'comparison of failed touches with no outgoing packet. These pairs '
        'are across different arrivals, unlike the within-approach TT2322 test.',
        gate='Require at least 60 percent agreement among optically missing '
        'failed contacts in each group, above command only in both. Seek at '
        'least 70 percent for the hybrid among all failed contacts in each.'))


def public(w,models,optics):
    ticks = w['ticks']
    x = ticks[0]['x']
    _,eta = S.P.K.predict(x,optics)
    q = np.full((1,32,5),np.nan)
    ref = np.full_like(q,np.nan)
    for j,t in enumerate(ticks[:32]):
        q[0,j] = t['q'][:5]
    for j,t in enumerate(ticks[1:33]):
        ref[0,j] = t['ref'][:5]
    out = {}
    for mode in G.MODES:
        a,valid = G.features(np.array([x]),np.array([eta]),q,ref,mode)
        out[mode] = float(1.-models[mode].predict(a)[0]) if valid[0] else None
    out['optical'] = B.V.optical(w.get('outgoing',[]))
    # Lexicographic fallback. The TT2320 proxy orders visible trajectories.
    out['hybrid'] = (-1./(1.+out['optical']) if out['optical'] is not None else out['body'])
    return out


def labelled():
    models = H.models()
    optics = H.U.D.Z.E.bank()[2]
    source = _read(B.V.DATA)
    for (group,folder,r,p,w),v in zip(B.V.records(),source,strict=True):
        assert r['prefix']==v['prefix']
        if group=='practice':
            continue
        score = public(w,models,optics)
        assert score['optical']==v['estimate']
        yield dict(**v,scores=score)


def report():
    rows = _read(DATA)
    out = {}
    for name in ('rapid','drill'):
        failed = [r for r in rows if r['group']==name and r['touched'] and not r['paid']]
        def scores(part):
            return {k:B.V.agreement([dict(teacher=r['teacher'],estimate=r['scores'][k])
                                     for r in part])['agreement'] for k in part[0]['scores']}
        hidden = [r for r in failed if r['estimate'] is None]
        out[name] = dict(n=len(failed),missing=len(hidden),measurable=sum(
            r['scores']['body'] is not None for r in failed),fault=scores(failed),hidden=scores(hidden))
    passed = all(g['hidden']['body']>=.6 and g['hidden']['body']>g['hidden']['command'] for g in out.values())
    hybrid = all(g['fault']['hybrid']>=.70 for g in out.values())
    return dict(plan=_hash(PLAN),data=_hash(DATA),groups=out,passed=passed,hybrid=hybrid)


if __name__=='__main__':
    design()
    _write(DATA,list(labelled()))
    s = report()
    _write(ROOT/'summary.json',s)
    print(s)
