"""Measure the cost of returning from an observed early preparation to a stock moving state."""
from argparse import ArgumentParser
from contextlib import closing
from itertools import combinations
from pathlib import Path

import numpy as np

from . import (tt323_partial_feedback as partial, tt328_continuous_feedback as course,
               tt328_preparation_diagnostic as prior)
from .tt19_view_full_game import digest_json
from .tt258_matched_receives import arrival
from .tt4_transfer_trial import _hash,_read,_write
from .tt31_ready import centered

ROOT=Path('artifacts/tt332_rejoin_diagnostic')
PLAN=ROOT/'protocol.json'
TAPE=ROOT/'attained-prefixes.json.gz'
RESULT=ROOT/'results.json'
STOCK=course.ROOT/'stock.json.gz'
GEOMETRY=prior.GEOMETRY
# Three known mismatches and two fixed routine receipts. These are diagnostics, never a fit/hold split.
CASES=(4083,11066,14044,12004,12648)
DT=partial.DT


def seal():
    if PLAN.exists():
        p=_read(PLAN)
        if any(_hash(Path(k))!=h for k,h in p['inputs'].items()):raise ValueError('An original realized trajectory changed')
        return p
    docs={k:_read(f) for k,f in [('stock',STOCK),('geometry',GEOMETRY)]}
    rows={k:{r['shot']['id']:r for r in d['rows']} for k,d in docs.items()}; specs=[]
    for ident in CASES:
        a,b=[rows[k][ident] for k in ('stock','geometry')]; t=b['tt328']['episodes'][0]['changed'][0]['tick']
        if a['actions'][:t]!=b['actions'][:t]:raise ValueError('Early shared action prefix not intact')
        opens=[r['placements']['delivered'][0] for r in (a,b)]
        if arrival(a['events'],opens[0])!=arrival(b['events'],opens[1]):raise ValueError('Not a matched physical first receipt')
        notes=a['searches']; fir=notes[0]['tick']; strong=next((n['tick'] for n in notes if n.get('chosen') and n.get('robust')==2),None)
        first_choice=next((n['tick'] for n in notes if n.get('chosen')),None)
        hit=opens[0]['near_contact']; stop=round(hit['time']/DT) if hit else fir+24
        limit=min(len(a['actions']),len(b['actions']),stop+4)
        specs.append(dict(id=ident,first_action=t,first_stock_search=fir,first_nominal_stock_choice=first_choice,
                           first_robust_stock_choice=strong,stock_contact_tick=stop,limit=limit,
                           opening_paid=[q['near_landed'] for q in opens]))
    p=dict(inputs={str(f):_hash(f) for f in (STOCK,GEOMETRY,partial.PLAN,course.PLAN)},specs=specs,
           scope='Blind action-only replay of each exact real first-receive prefix. No new interventions, tuning, '
                 'or claim that a kinematic envelope guarantees a legal stroke. The later factual stock path '
                 'is evaluator only. Compare absolute joint/reference recovery at factual and provisional clocks, '
                 'with a control-to-control falsification of the calibrated physical envelope.')
    ROOT.mkdir(parents=True,exist_ok=True);_write(PLAN,p)
    return p


def replay(a,card,source,n):
    a.launch(source['shot'],card=card);a.partner.reset(seed=card['seed']);act=a._arm_ids[1][2]; curves=[]
    for t in range(n+1):
        q=a.joints[:5]; ref=a.data.ctrl[act][:5]
        curves.append([t,*q,*ref])
        if t<n:a.exchange(source['actions'][t],np.zeros(5))
    if digest_json(a.events)!=digest_json(source['events'][:len(a.events)]):
        raise ValueError('Fixed action replay drifted before the measured prefix')
    curve=np.asarray(curves,dtype=float)
    return dict(trace=curve.tolist(),native_prefix_events=len(a.events),native_prefix_sha256=digest_json(a.events))


def capture():
    p=seal(); docs={k:_read(f) for k,f in [('stock',STOCK),('geometry',GEOMETRY)]}
    rows={k:{r['shot']['id']:r for r in d['rows']} for k,d in docs.items()}
    cards={c['id']:c for c in docs['stock']['cards']}; output=[]
    with centered(docs['stock']['ready']),course.origin.fast.enabled(),closing(course.STOCK.opponent.arena()) as a:
        steps=(a._joint_increments[a._arm_ids[1][2]][:5]*a.control_dt/a.model.opt.timestep*.8).tolist()
        for s in p['specs']:
            i=s['id']; n=s['limit']; d={k:replay(a,cards[i],r[i],n) for k,r in rows.items()}
            # The original early policy logged actual encoders at its changed controls. Re-observe them here.
            act=rows['geometry'][i]['tt328']['episodes'][0]['changed']
            gap=max(np.linalg.norm(np.array(d['geometry']['trace'][q['tick']][1:6])-q['q']) for q in act if q['tick']<=n)
            if gap>1e-10:raise ValueError('Observed encoders disagree with original early sensor archive')
            output.append(dict(spec=s,capture=d,original_public_encoder_max_error_rad=float(gap)))
            print(i,n,flush=True)
    _write(TAPE,dict(protocol_sha256=_hash(PLAN),ref_step_max_rad=steps,rows=output))


def integral(lines,t,end,maximize):
    """Exact integral of an upper/lower piecewise linear envelope with three lines."""
    ends=[t,end]
    for (x,u),(y,v) in combinations(lines,2):
        if abs(u-v)>1e-12:
            cross=(y-x)/(u-v)
            if t<cross<end:ends.append(cross)
    xx=np.array(sorted(set(ends)));s=np.array([x+u*xx for x,u in lines]); y=(np.max(s,axis=0) if maximize else np.min(s,axis=0))
    return float(.5*np.sum(np.diff(xx)*(y[1:]+y[:-1])))


def dynamic(v0,v1,T,vlo,vhi,alo,ahi):
    """Displacement interval for independently accel/rate-bound axes, terminal rate included."""
    # Out-of-band end velocities do not by themselves make a real calibrated plant impossible.
    # Admit the endpoints' independently attained rates to avoid a vacuous truncation here.
    a=min(vlo,v0,v1); b=max(vhi,v0,v1)
    if v1-v0>ahi*T+1e-10 or v1-v0<alo*T-1e-10:
        return None
    hi=((b,0.),(v0,ahi),(v1-alo*T,alo))
    lo=((a,0.),(v0,alo),(v1-ahi*T,ahi))
    return integral(lo,0.,T,True),integral(hi,0.,T,False)


def at(qa,qb,t,k,step,limits):
    now=qa[t,1:6];goal=qb[k,1:6]; r=qa[t,6:];rgoal=qb[k,6:]
    cur=(qa[t,1:6]-qa[t-1,1:6])/DT;end=(qb[k,1:6]-qb[k-1,1:6])/DT
    diff=goal-now;T=(k-t)*DT
    err=np.maximum(0.,abs(rgoal-r)-(k-t)*step); require=[]
    for u,v,x,(lo,hi,a,b) in zip(cur,end,diff,limits,strict=True):
        p=dynamic(u,v,T,lo,hi,a,b)
        require.append(None if p is None else float(max(0.,p[0]-x,x-p[1])))
    return dict(ref_outside_rad=err.tolist(),dynamic_position_outside_rad=require,
                rate_pair_reachable=all(x is not None for x in require),
                ref_possible=bool(max(err)<=1e-9),
                dynamic_and_ref_possible=bool(max(err)<=1e-9 and all(x is not None and x<=1e-9 for x in require)))


def projected_first(stock,geometry,t,k,step):
    """Evaluator-only closest first reference still able to rejoin factual stock by k."""
    r0=stock[t,6:];end=stock[k,6:];base=stock[t+1,6:];intent=geometry[t+1,6:]
    spare=(k-t-1)*step
    lo=np.maximum(r0-step,end-spare);hi=np.minimum(r0+step,end+spare)
    if np.any(lo>hi+1e-9):raise ValueError('Factual stock path violated its own reference projection')
    allowed=np.clip(intent,lo,hi)
    norm=lambda a:float(np.linalg.norm(a))
    actual=norm(intent-base)
    return dict(candidate_residual_rad=(intent-base).tolist(),retained_residual_rad=(allowed-base).tolist(),
                projected_norm_rad=norm(allowed-base),candidate_norm_rad=actual,
                fraction_l2_retained=norm(allowed-base)/max(actual,1e-9))


def report():
    p=seal();d=_read(TAPE)
    if d['protocol_sha256']!=_hash(PLAN):raise ValueError('Replays are from a different causal docket')
    env=partial.checked()['physical_envelope'];lim=np.c_[np.asarray(env['velocity_rad_s']).T,np.asarray(env['acceleration_rad_s2']).T]
    step=np.array(d['ref_step_max_rad']); results=[]
    for row in d['rows']:
        s=row['spec'];a,b=[np.array(row['capture'][k]['trace']) for k in ('stock','geometry')]
        start=s['first_action']; k=s['first_stock_search']; cut=s['stock_contact_tick']; n=len(a)-1
        stamps=sorted(set([start+1,start+3,start+6,k-1,k,k+5,cut-3]));records=[]; immediate=[]
        for t in range(start+1,min(k+8,n)):
            mm=at(b,a,t,k,step,lim) if t<k else None
            immediate.append(dict(tick=t,within_original_first_search_window=mm))
        for t in stamps:
            if t>n:continue
            ret=next((g for g in range(t+1,min(cut,n)+1) if at(b,a,t,g,step,lim)['dynamic_and_ref_possible']),None)
            ref=next((g for g in range(t+1,min(cut,n)+1) if at(b,a,t,g,step,lim)['ref_possible']),None)
            return_same=next((g for g in range(t+1,min(cut,n)+1) if at(a,a,t,g,step,lim)['dynamic_and_ref_possible']),None)
            records.append(dict(tick=t,after_first_action=t-start,measured_joint_gap_rad=(b[t,1:6]-a[t,1:6]).tolist(),
                 reference_gap_rad=(b[t,6:]-a[t,6:]).tolist(),ref_only_earliest_rejoin=ref,
                 attained_outer_earliest_rejoin=ret,stock_recovers_its_own_reference_path_by=return_same,
                 at_first_stock_search=(at(b,a,t,k,step,lim) if t<k else None),
                 at_original_stock_touch=(at(b,a,t,cut,step,lim) if t<cut<=n else None)))
        first_closed=next((q['tick'] for q in immediate if q['within_original_first_search_window']
                           and not q['within_original_first_search_window']['dynamic_and_ref_possible']),None)
        results.append(dict(spec=s,known_native_envelopes=records,all_early_stop_checks=immediate,
                     first_residual_projection_for_exact_search_deadline=projected_first(a,b,start,k,step),
                     earliest_measured_loss_of_joinability_at_original_search_tick=first_closed))
    _write(RESULT,dict(protocol_sha256=_hash(PLAN),inputs_sha256=_hash(TAPE),rows=results))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('stage',choices=('seal','capture','report'));s=p.parse_args().stage
    if s=='seal':seal()
    elif s=='capture':capture()
    else:report()
