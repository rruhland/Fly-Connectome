"""Use measured sparse signed effects to propose only three small native rate changes."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt274_direct_rate_search as prior, tt277_signed_echo as data
from .tt4_transfer_trial import _hash, _read, _write
from .tt29_rally_physics import DRAG

ROOT = data.ROOT
PLAN = ROOT/'native-plan.json'
MAX_RATE = (.055, .11, .18)
LEARN_WINDOW = 7
FORWARD_BUDGET = .22


def mean_issued(note):
    lookup = {r['tick']-note['gate']: np.asarray(r['actual'][:5]) for r in note['received']}
    if not all(k in lookup for k in range(LEARN_WINDOW)):
        raise ValueError('Contrast not physically observed for the common initial controller window')
    return np.asarray([lookup[k] for k in range(LEARN_WINDOW)]).mean(axis=0)


def boundary_loss(p,v):
    p,v = np.asarray(p).copy(),np.asarray(v).copy()
    net = None
    for _ in range(320):
        if p[2]<.78 and v[2]<0:
            break
        step = p+.005*v
        if p[1]<0 <= step[1] and net is None:
            net = float(p[2]+(step[2]-p[2])*(-p[1])/(step[1]-p[1]))
        p=step
        v+=.005*(data.GRAVITY-DRAG*np.linalg.norm(v)*v)
    wide=1.20*max(0.,abs(p[0])-.735)
    depth=max(0., .025-p[1], p[1]-1.35)
    lift=1.35*max(0.,.943-net) if net is not None else .35
    return float(wide+depth+lift)


def proposals():
    optical=_read(ROOT/'innovation.json')
    if not optical['passes']:
        raise ValueError('No public signed relation passed physical audit')
    old=_read(prior.ROOT/'results.json')
    selected=[q for q in optical['contrasts'] if q['interval_gap_mps']>=.23]
    D, Z = [], []
    for row in selected:
        a,b=row['pair']
        x,y=[_read(ROOT/(i+'-public.json.gz')) for i in (a,b)]
        # Only public fit and physically issued command edges define the map.
        # Native after-contact speeds audited observer validity, not regression.
        q,p=[optical['fits'][i]['fit'] for i in (a,b)]
        D.append(mean_issued(x)-mean_issued(y))
        Z.append(np.asarray(q['outbound'])-p['outbound'])
    A,B=np.asarray(D),np.asarray(Z)
    if len(A)!=2 or np.linalg.matrix_rank(A)!=2:
        raise ValueError('Actual signed evidence spans fewer than two tested motor directions')
    transform=np.linalg.solve(A@A.T+.003*np.eye(len(A)), B)
    shape=np.minimum(1.,(np.arange(LEARN_WINDOW)+1.)/3.).mean()
    where=np.asarray(optical['fits']['zero']['fit']['outbound'])
    p=optical['fits']['zero']['fit']
    # Centre only locates the physical boundary forecast, not candidate eligibility.
    fit=_read(ROOT/'results.json')['readouts'][0]['geometry']
    pos=np.asarray(fit['center'])
    baseline=boundary_loss(pos,where)
    out=[]
    for amp in MAX_RATE:
        best=None
        # This is a finite lookup over the two already identified directions.
        # No physics interactions are performed to choose the next vector.
        for t in np.linspace(0,2*np.pi,72,endpoint=False):
            direction=np.array([np.cos(t),np.sin(t)])@A
            pulse=direction*(amp/np.max(np.abs(direction)))
            estimated=where+(shape*pulse@A.T)@transform
            if estimated[1] < where[1]-FORWARD_BUDGET:
                continue
            loss=boundary_loss(pos,estimated)
            if best is None or loss<best['optical_boundary_loss_m']:
                best=dict(rate_delta=pulse.tolist(),estimated_departure=estimated.tolist(),
                          optical_boundary_loss_m=loss,max_rate_diff=amp)
        if best is None or best['optical_boundary_loss_m']>=baseline-.004:
            raise ValueError('No supported small expected improvement preserving forward pace')
        out.append(best)
    return dict(rate_differences=A.tolist(), measured_stereo_effects=B.tolist(),rank=2,
                anchor_outbound=where.tolist(),anchor_cost=baseline,proposals=out,
                support=old['stock']['gate']['public'])


def seal():
    learned=proposals()
    src=prior.checked()
    inputs=(Path(__file__),ROOT/'innovation.json',ROOT/'results.json',prior.PLAN,prior.SOURCE)
    doc=dict(schema='tt277-additive-three-probe-local-optical-trust',assessment=src['assessment'],held=src['held'],
             inputs={str(f):_hash(f) for f in inputs},fit=learned,
             actuator='Add a smoothly gated rate pulse in the measured two-dimensional motor span. '
                      'Unlike TT274, shrinking the coefficient continuously approaches the exact stock action.',
             schedule='At most three physical trials on the same observed practice anchor, one each under '
                      'the three fixed amplitudes. No added grid or adjustment from native truth. Real legal '
                      'pay and reply required to freeze, then exact reissue and the existing independent wing '
                      'and paid routine assays. No follow-up if all three miss.')
    if PLAN.exists() and _read(PLAN)!=doc:
        raise ValueError('Changed precommitted trust proposals')
    if not PLAN.exists():
        _write(PLAN,doc)
    print('proposals',learned,flush=True)
    return doc


def action(stock,theta,age,vision,q,reference):
    # Causal gate and termination inherited, with optional protection of a
    # newly earned stock plan. No permanent target or feed-specific action.
    g = min(1.,(age+1.)/3.,(prior.MAX_FRAMES-age)/3.)
    u=stock.copy()
    u[:5]=np.clip(u[:5]+max(0.,g)*theta,-.8,.8)
    return u


def run():
    p=seal()
    outcomes=[]
    prog=p['fit']['proposals']
    with patch.object(prior,'ROOT',ROOT),patch.object(prior,'PLAN',PLAN),patch.object(prior,'executed_rates',action):
        for i,r in enumerate(prog):
            outcome=prior.play(f'trust-{i+1}',p['assessment'][0],r['rate_delta'],p['fit']['support'])
            outcomes.append(outcome)
        confirmed=None
        held=[]
        earned=[r for r in outcomes if r['paid'] and r['answered'] and r['same_ball']
                and r['issued_ticks']>=prior.NEED]
        if earned:
            called=earned[0]
            confirmed=prior.play('trust-repeat',p['assessment'][0],called['theta'],p['fit']['support'])
            if confirmed['paid'] and confirmed['answered'] and confirmed['issued_ticks']>=prior.NEED:
                held=[prior.play(f'trust-held-{i+1}',c,called['theta'],p['fit']['support'])
                      for i,c in enumerate(p['held'])]
    _write(ROOT/'native-results.json',dict(plan_sha256=_hash(PLAN),training=outcomes,
                                         policy_confirmed=confirmed,held=held))
    print('TT277 actual trials done',len(earned),'verified',bool(confirmed),'held',len(held),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('seal','run'))
    (seal if parser.parse_args().stage=='seal' else run)()
