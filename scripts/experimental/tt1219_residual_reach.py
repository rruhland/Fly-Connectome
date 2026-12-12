"""Matched native test of centering after the last ordinary release adjustment."""
from pathlib import Path
from time import process_time
import sys

import numpy as np

from . import tt1218_release_forecast as prior, tt758_wide_response as reach
from . import tt919_combined_skills as combined, tt934_early_games as early, tt962_low_course as low
from .tt4_transfer_trial import _hash, _read, _write

P, N = prior.P, prior.control.N
S, O = reach.S, reach.O
ROOT = Path('artifacts/tt1219_residual_reach')
PLAN = ROOT/'protocol.json'


def design():
    p = _read(prior.PLAN)
    data = prior.ROOT/'summary.json'
    assert _read(data)['protocol']==_hash(prior.PLAN)
    files = [ROOT/"initial-protocol.json",Path(__file__),Path(reach.__file__),Path(reach.V.N.__file__),Path(O.__file__),
             Path(N.__file__),Path(low.__file__),Path(combined.__file__),Path(early.__file__),
             Path(reach.L.__file__),prior.PLAN,data]
    p['pins'].update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    _write(PLAN,dict(pins=p['pins'], method='All TT1187, TT1203 prior and then TT919, TT934 '
        'and TT962 slow decisions. Compute the TT1218 predictor from the single committed '
        'movement even when the later measured crossing was unavailable. Select predicted '
        'offset beyond 76 mm, change nothing on other shots. From the same actual native '
        'prefix through release compare baseline, an additional TT758 35 mm bounded correction '
        'toward the predicted ball in the paddle plane, and its negative. Keep ten drive '
        'commands with encoder feedback then hold. Require signed command replay, same arrival '
        'and unmodified legal status. This excludes any optical stop after separation and '
        'any subsequent recovery. Counts describe single strokes only. Stop after 45 process '
        'CPU seconds between cases if needed and list any untested rows.',
        gate='At least two net saves on rapid shots with no losses. Require no net loss on '
        'other tested shots, and better than reversal. No new game or promotion.'))


def adjustment(arm, ticks, j, m, t, path):
    pred = prior.forecast(arm,ticks,j,path)
    if pred is None or np.linalg.norm(pred)<=76.:
        return None
    q = path[min(10,max(0,round(t)))]
    shaft = P.model.basis(q,*arm.sign)[0,:,9]
    across = np.cross(arm.pose(q)[0,3:],shaft)
    direction = (shaft*pred[0]+across*pred[1])/np.linalg.norm(pred)
    return pred,reach.response(m,t,path,direction,0.)[1]


def context(study):
    return {1187:N.course,1203:N.course,934:early.course,919:combined.context,962:low.course}[study]


def branch(pt, leg, release, model, drive, delta):
    w = pt['windows'][leg]
    h = w['ticks']
    t = w['t']+release
    a,(_,_,stride,lo,hi) = S.M.WORLD[0]
    a.launch(pt['shot'],card=pt['card'])
    a.partner.reset(seed=pt['card']['seed'])
    ref = np.array(_read(S.C.NEAR.source.PLAN)['ready'])
    for u in pt['actions'][:t]:
        prev = a.joints.copy()
        end,cap,_ = O.advance(a,u)
        assert not end and not cap
        ref = np.clip(ref+stride*u,lo,hi)
    assert a.joints.tolist()==h[release]['q'] and ref.tolist()==h[release]['ref']
    assert prev.tolist()==h[release-1]['q']
    state = O.save(a)
    receipt = reach.A.receipts.arrival(pt['events'],pt['placements']['delivered'][leg])
    case = dict(leg=leg,arrival=receipt)
    results=[]
    for sign in (0,1,-1):
        value = reach.V.N.execute(case,state,h[release-1:release+1],drive+sign*delta,model.actor,True)
        hit = a.point_placements()['delivered'][leg]['near_contact']
        value.update(hit=hit['step']-t if hit else None)
        results.append(value)
    base=results[0]
    count=min(len(base['tape']),base['hit'] or 10)
    assert base['tape'][:count]==pt['actions'][t:t+count]
    assert base['legal']==pt['credit'][leg]['legal']
    return dict(case=case, results=results)


def run():
    assert all(_hash(Path(f))==h for f,h in _read(PLAN)['pins'].items())
    start=process_time()
    m=N.T.motor('prior')
    arm=P.model.Arm()
    inputs=_read(prior.ROOT/'summary.json')['rows']
    rows=[]
    S.C.worker([1])
    a=S.M.WORLD[0][0]
    a.max_steps=1000000
    for i,r in enumerate(inputs):
        if r['study'] in (957,969,994):
            continue
        pt=_read(Path(r['file']))['points'][r['point']]
        leg=r['leg']
        ticks=pt['windows'][leg]['ticks']
        j=prior.release(ticks)
        assert j==r['release']
        if j is None:
            continue
        e=pt['credit'][leg]['eligibility']
        model,d,t,path,u=prior.movement(m,bool(e.get('early')),ticks,j)
        change=adjustment(arm,ticks,j,model,t,path)
        if change is None:
            continue
        pred,delta=change
        row=dict(row=i,study=r['study'],launch=r['launch'],leg=leg,release=j,
                 predicted=pred.tolist(), paid=r['paid'])
        f=ROOT/f'case-{i:03}.json.gz'
        if not f.exists() and process_time()-start<45:
            with context(r['study'])(a), S.C.NEAR.local.partner.enabled([]):
                val=branch(pt,leg,j,model,d,delta)
            _write(f,dict(protocol=_hash(PLAN),**row,delta=delta.tolist(),**val))
        if f.exists():
            z=_read(f)
            assert z['protocol']==_hash(PLAN) and z['delta']==delta.tolist()
            row.update(hash=_hash(f),legal=[v['legal'] for v in z['results']],
                       hit=[v['hit'] for v in z['results']])
        print(i,r['study'],r['launch'],row.get('legal'),row.get('hit'),process_time()-start,flush=True)
        rows.append(row)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),rows=rows,cpu=process_time()-start))


if __name__=='__main__':
    for step in sys.argv[1:]:
        {'design':design,'run':run}[step]()
