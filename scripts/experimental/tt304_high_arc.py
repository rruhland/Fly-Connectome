"""Opponent-only physical high-opening family and matched native commissioning."""
from argparse import ArgumentParser
from collections import Counter
from contextlib import closing
from functools import lru_cache
import inspect
from pathlib import Path
from textwrap import dedent
from unittest.mock import patch

import numpy as np

from . import tt29_partner as mechanics, tt54_opponent_approx as rank
from . import tt273_cell_opponent as stock, tt273_cell_commission as station
from . import tt300_height_rank_trial as old, tt298_far_exposure as ledgers
from .tt253_native_bounce import bounce, kernel as bounce_kernel
from .tt4_transfer_trial import _hash, _read, _write
from .tt19_view_full_game import digest_json
from .tt31_ready import centered
from .tt31_curriculum import card
from .tt29_rally_physics import TABLE_TOP, measured_launches

ROOT=Path('artifacts/tt304_high_arc')
DIAG=ROOT/'candidate-calibration.json'
PLAN=ROOT/'protocol.json'
TAPES=ROOT/'points.json.gz'
SEED=304021826
BASE=mechanics.PracticePartner._plan
GRAVITY=9.81


def high_option(o):
    return o.startswith('cell:') and int(o.split(',')[1])>=25


class CapturePartner(stock.CellPartner):
    def _outgoing(self, p,v,w,min_y):
        req=self.requests[-1]
        if high_option(req['sector']):
            self.trace.append((np.array(p), np.array(v), np.array(w), req['sector'], req['target'], min_y))
        return super()._outgoing(p,v,w,min_y)


def crossing(path, y):
    if not len(path) or y<min(path[:,2]) or y>max(path[:,2]):
        return None
    return np.array([np.interp(y,path[::-1,2],path[::-1,j]) for j in range(7)])


def diagnose():
    if DIAG.exists():
        return _read(DIAG)
    a300=_read(old.TAPES); protocol=_read(old.PROTOCOL)
    starts=[a for a in a300['pairs'] if a['card']['atlas_stratum']=='high_new'][:4]
    rows=[]; references=[]
    with centered(protocol['ready']),closing(stock.arena()) as a:
        a.partner=CapturePartner(a,fallback=True)
        for item in starts:
            c=item['card']; a.partner.trace=[]
            with patch.object(mechanics,'_flight_approx',rank.approximate):
                factual=station.play(a,c,item['stock']['shot'])
            if any(digest_json(factual[k])!=digest_json(item['stock'][k]) for k in ('events','actions','placements')):
                raise ValueError('Candidate logging changed standing stock play')
            scope=[]
            for p,v,w,sector,target,min_y in a.partner.trace:
                flight=a.partner.flight
                n=bounce(flight,(p,v,w),half_width=a.table_half_width,half_length=a.table_half_length)
                path=flight.outgoing(p,v,w,min(min_y,-1.85)); q=crossing(path,target[1]); k=tuple(map(int,sector[5:].split(',')))
                lo,hi=stock.cell_bounds(k)
                shell=path[(path[:,2]>=lo[1])&(path[:,2]<hi[1])]
                scope.append(dict(target=target,cell=list(k),bounce=n.tolist() if n is not None else None,
                    request_depth_crossing=q.tolist() if q is not None else None,
                    max_z_in_shell=max(shell[:,3]).item() if len(shell) else None,
                    exact_certificate=bool(stock.atlas().screen(path,k,target))))
            rows.append(dict(release=c['id'],native_unchanged=True, options=scope))
        for case in _read(ledgers.ROOT/'results.json')['high_actual']:
            path=Path('artifacts')/ledgers.ROLES[case['course']][0]/(case['role']+'.json.gz')
            row=next(r for r in _read(path)['rows'] if r['shot']['id']==case['release'])
            offer=next(r for r in row['placements']['delivered'] if r['leg']==case['leg']); b=offer['near_bounce']
            depart=next(e for e in row['events'] if e['kind']=='separation' and e.get('collider')=='rival_racket'
                        and offer['far_contact']['time']<=e['time']<=b['time'])
            incoming=next(e['incoming'] for e in row['events'] if e['kind']=='bounce' and e['time']==b['time'])
            flight=a.partner.flight.outgoing(depart['ball'],depart['velocity'],depart['spin'],-1.85)
            q=crossing(flight,case['witness'][2])
            references.append(dict(release=case['release'],leg=case['leg'], actual_bounce_age_s=b['time']-depart['time'],
                 actual_bounce=b['location'],first_prebounce_velocity=incoming,
                 actual_bounce_to_witness_s=case['witness'][0]-(b['time']-depart['time']),
                 actual_witness=case['witness'],isolated_same_depth=q.tolist() if q is not None else None,
                 outgoing={k:depart[k] for k in ('ball','velocity','spin')}))
    candidates=[q for row in rows for q in row['options']]; have=[q for q in candidates if q['request_depth_crossing'] is not None]
    x=lambda data:np.quantile(data,[0,.25,.5,.75,1]).tolist() if len(data) else None
    aggregate=dict(native_candidates=len(candidates),legal_bounces=sum(q['bounce'] is not None for q in candidates),
             has_target_depth=len(have),depth_crossing_height_m=x([q['request_depth_crossing'][3] for q in have]),
             depth_crossing_vertical_mps=x([q['request_depth_crossing'][6] for q in have]),
             depth_crossing_time_s=x([q['request_depth_crossing'][0] for q in have]),
             height_error_actual_minus_goal_m=x([q['request_depth_crossing'][3]-q['target'][2] for q in have]),
             bounce_y_m=x([q['bounce'][1] for q in candidates if q['bounce'] is not None]),
             attaining_minimum_height_somewhere_in_its_depth_shell=int(sum(q['max_z_in_shell'] is not None and q['max_z_in_shell']>=stock.cell_bounds(q['cell'])[0][2] for q in candidates)),
             exact_high=sum(q['exact_certificate'] for q in candidates))
    result=dict(inputs={str(p):_hash(p) for p in (old.TAPES,old.PROTOCOL,ledgers.ROOT/'results.json')},
         first_four_assigned_TT300_high_opponents=rows,previous_five_real_high_arrivals=references,summary=aggregate)
    ROOT.mkdir(exist_ok=True,parents=True);_write(DIAG,result)
    print(aggregate,flush=True); return result


def inverse_departure(p,target,band,age,arc,short_ball):
    """Couple the landing depth and physical loft to the required rebound phase.

    Linear drag and one approximate effective bounce produce a candidate only.
    Neither approximation participates in stock contact or qualification.
    """
    # Preserve the exact 486 (or short-ball 810) rows per stock strike window.
    # Reinterpret the original three pace slots as effective vertical bounce
    # ratios, the loft slots as time since bounce, and two depth slots as the
    # short (downward) versus long (lob) pre-bounce branch.
    tau=np.interp(age,[0.,.065,.13,.21,.30],[.20,.23,.26,.29,.32]) if short_ball else np.interp(
        age,[-.055,.018,.092],[.225,.273,.322])
    e=np.interp(band,[-.60,.20,.95],[.90,.94,.98])
    k=np.where(arc==0.,.76,.54); g=GRAVITY
    z=p[:,2]; desired_z=target[2]
    w=(desired_z-TABLE_TOP+g*tau/k)*k/(-np.expm1(-k*tau))-g/k
    # Require at least the incident speed of a nominal free drop from the
    # selected far strike height. Otherwise the two inverse branches vanish.
    lo=np.zeros(len(z)); hi=np.ones(len(z))
    for _ in range(27):
        t=(lo+hi)*.5; reached=g*t/k+g*np.expm1(-k*t)/(k*k)
        below=reached<z-TABLE_TOP
        lo=np.where(below,t,lo);hi=np.where(below,hi,t)
    incident=np.maximum(w/e, g*(-np.expm1(-k*(lo+hi)*.5))/k+.012)
    # With final vertical velocity fixed by the bounce, vertical displacement
    # is convex in pre-bounce time, with its one minimum at zero launch loft.
    neutral=-np.log1p(-k*incident/g)/k
    lo=np.where(arc==0.,0.,neutral);hi=np.where(arc==0.,neutral,1.20)
    for _ in range(27):
        t=(lo+hi)*.5
        reached=(g/k-incident)*np.expm1(k*t)/k-g*t/k
        updates_lo=np.where(arc==0.,reached>TABLE_TOP-z,reached<TABLE_TOP-z)
        lo=np.where(updates_lo,t,lo);hi=np.where(updates_lo,hi,t)
    pre=np.clip((lo+hi)*.5,.43-tau,.915-tau)
    vz=(TABLE_TOP-z+g*pre/k)*k/(-np.expm1(-k*pre))-g/k
    # Tangential retention is applied only at the proposed first bounce.
    travel=(-np.expm1(-k*pre)-.96*np.exp(-k*pre)*np.expm1(-k*tau))/k
    xy=(np.asarray(target)[:2]-p[:,:2])/travel[:,None]
    return np.c_[xy,vz],np.zeros(len(z))


def revised_source(source):
    start='    length = p[:, 1] - target[1]'
    stop='    delta = launch - v'
    check='    scores = _flight_approx(out_p, out_v, out_w, target)'
    if any(source.count(s)!=1 for s in (start,stop,check)):
        raise ValueError('Stock far candidate implementation no longer has reviewed sites')
    return (source[:source.index(start)] +
            '    launch, loft_diff = inverse_departure(p, target, pace_diff, loft_diff, short, short_ball)\n'+
            source[source.index(stop):]).replace(check,'    scores = mechanics._flight_approx(out_p, out_v, out_w, target)')


@lru_cache(maxsize=1)
def inverse_plan():
    src=revised_source(dedent(inspect.getsource(BASE)))
    env=dict(vars(mechanics),mechanics=mechanics,inverse_departure=inverse_departure)
    exec(compile(src,'<tt304 stock plan with inverse emission only>','exec'),env)
    return env['_plan']


class InversePartner(stock.CellPartner):
    def _plan(self,*a,**kw):
        alt=inverse_plan()
        def family(receiver,*args,**opts):
            f=alt if receiver is self and high_option(self.requests[-1]['sector']) else BASE
            return f(receiver,*args,**opts)
        with patch.object(mechanics.PracticePartner,'_plan',family):
            return super()._plan(*a,**kw)


def seal():
    if PLAN.exists():
        return checked()
    if not DIAG.exists():
        raise ValueError('Run archived physical candidate calibration first')
    p300=_read(old.PROTOCOL); deny={c['id'] for c in p300['cards']}
    feed=old.existing.train.FEEDS; all_shots=measured_launches(feed)
    old_exact={tuple(v for k,v in sorted(s.items()) if k!='id') for s in p300['shots'].values()}
    rng=np.random.default_rng(SEED); picks=[]
    held=[Path('artifacts')/d/'protocol.json' for d,_ in ledgers.ROLES.values()]
    for f in held:
        choices=[x['id'] for x in _read(f)['assessment'] if x['id'] not in deny
                 and tuple(v for k,v in sorted(all_shots[x['id']].items()) if k!='id') not in old_exact]
        options=rng.choice(choices,4,replace=False); deny.update(options)
        old_exact.update(tuple(v for k,v in sorted(all_shots[i].items()) if k!='id') for i in options)
        picks.extend(zip(options,['high_new','high_new','high_new','moderate_new'],strict=True))
    blocked={c[k] for c in p300['cards'] for k in ('seed','reply_seed')}
    for f in held:
        for r in old.existing.records(_read(f)):
            blocked.update(r[k] for k in ('seed','reply_seed') if isinstance(r.get(k),int))
    def seed():
        while (z:=int(rng.integers(1,2**30))) in blocked:
            continue
        blocked.add(z); return z
    cards=[]
    for index,j in enumerate(rng.permutation(len(picks))):
        i,kind=picks[j]
        cards.append(dict(card(int(i),'full',index,seed()),atlas_stratum=kind,
                    opening='random',profile='reach',reply_seed=seed()))
    files=(old.PROTOCOL,DIAG,feed,Path(stock.__file__),Path(mechanics.__file__),Path(station.__file__),
           Path(rank.__file__),stock.ATLAS,stock.ROUTES,*stock.OFFER_SOURCES,*held)
    p=dict(inputs={str(f):_hash(f) for f in files},seed=SEED,cards=cards,ready=p300['ready'],
           shots={str(c['id']):all_shots[c['id']] for c in cards},
           origin='Outcome-blind recorded measurements from each of four fixed current held assignments, no TT300 recording reuse, new independent seeds',
           limits='Exactly the stock 486/810 rows per time window, stock 7/11 time windows, and 18 verified native candidates per tested option per pass. Stock ranking & final geometry.',
           change='Only high options replace approximate initial desired departure; joint inverse time, loft and bounce location, same normal/speed clipping/tangent steps.',
           advancement='At least two new exact selected high arrivals on different starts, no new failure after legal feed, and all four moderate control full events identical. No admitted case may be replaced or dropped.')
    _write(PLAN,p)
    print('sealed',[(c['id'],c['atlas_stratum']) for c in cards],flush=True)
    return p


def checked():
    p=_read(PLAN)
    if any(_hash(Path(f))!=v for f,v in p['inputs'].items()):
        raise ValueError('Frozen physical inputs changed')
    return p


def arena(inverse):
    a=stock.arena()
    if inverse:
        a.partner=InversePartner(a,fallback=True)
    return a


def run():
    p=checked(); rank.compiled();bounce_kernel();inverse_plan()
    current=_read(TAPES) if TAPES.exists() else dict(protocol_sha256=_hash(PLAN),pairs=[])
    if current['protocol_sha256']!=_hash(PLAN):
        raise ValueError('New or corrupted docket')
    with centered(p['ready']),closing(arena(False)) as a,closing(arena(True)) as b:
        for j,c in enumerate(p['cards'][len(current['pairs']):],len(current['pairs'])):
            pair={}; counts={}
            for role in ('inverse','stock') if j%2 else ('stock','inverse'):
                world=b if role=='inverse' else a
                calls=[]; orig=world.partner.impact.solve
                def count(*inputs):
                    calls.append(len(inputs[0])); return orig(*inputs)
                with patch.object(mechanics,'_flight_approx',rank.approximate),patch.object(world.partner.impact,'solve',count):
                    pair[role]=station.play(world,c,p['shots'][str(c['id'])])
                if any((n%486 or n>7*486) and (n%810 or n>11*810) for n in calls):
                    raise ValueError('Stock candidate grid budget changed')
                counts[role]=calls
            u,v=[old.first_receipt(pair[k]) for k in ('stock','inverse')]
            left,right=u['requests'],v['requests']
            if bool(left)!=bool(right):
                raise ValueError('One condition has no original reception')
            if left:
                fields=('observed_ball','observed_incoming','observed_spin','carriage','time_s','portfolio')
                if any(left[0][k]!=right[0][k] for k in fields):
                    raise ValueError('Different pre-plan far mechanical input or independently drawn portfolio')
            current['pairs'].append(dict(card=c,impact_grid_rows=counts,**pair));_write(TAPES,current)
            print(c['id'],c['atlas_stratum'],[(q['legal_delivery'],bool(q['high_native_exact']),q['first_fallback'],q['reason'])
                  for q in (u,v)],flush=True)


def report():
    p=checked(); r=_read(TAPES)
    if r['protocol_sha256']!=_hash(PLAN) or [q['card'] for q in r['pairs']]!=p['cards']:
        raise ValueError('Need full fixed docket')
    roles=('stock','inverse'); rows=[]
    for pair in r['pairs']:
        v={k:old.first_receipt(pair[k]) for k in roles}
        rows.append(dict(card=pair['card'],impact_grid_rows=pair['impact_grid_rows'],**v,
                    cpu_s={k:pair[k]['cpu_s'] for k in roles},
                    exact_event_match=v['stock']['actual_events_sha256']==v['inverse']['actual_events_sha256']))
    high=[q for q in rows if q['card']['atlas_stratum']=='high_new']; base=[q for q in rows if q not in high]
    won=[q for q in high if q['inverse']['high_native_exact'] and not q['stock']['high_native_exact']]
    lost=[q for q in high if q['stock']['high_native_exact'] and not q['inverse']['high_native_exact']]
    newfar=[q for q in rows if q['inverse']['eligible_legal_feed'] and q['stock']['legal_delivery'] and not q['inverse']['legal_delivery']]
    moderate_match=all(q['exact_event_match'] for q in base)
    def stats(group):
        result={}
        for t in roles:
            sub=[q[t] for q in group]
            result[t]=dict(assigned=len(group),feeds=sum(q['eligible_legal_feed'] for q in sub),
                deliveries=sum(q['legal_delivery'] for q in sub),high_exact=sum(bool(q['high_native_exact']) for q in sub),
                any_timed_high=sum(bool(q['other_high_native']) for q in sub),fallbacks=sum(q['first_fallback'] for q in sub),
                native_candidate_counts={f:sum(q['high_native_trials'][f] for q in sub) for f in sub[0]['high_native_trials']},
                isolated_impact_grid_rows=sum(sum(q['impact_grid_rows'][t]) for q in group),cpu_s=sum(q['cpu_s'][t] for q in group))
        return result
    result=dict(protocol_sha256=_hash(PLAN),high=stats(high),moderate=stats(base),
        new_high=[q['card']['id'] for q in won],lost_high=[q['card']['id'] for q in lost],
        new_far_failures=[q['card']['id'] for q in newfar],moderate_all_events_unchanged=moderate_match,
        qualified=len(won)>=2 and not newfar and moderate_match,points=rows)
    _write(ROOT/'results.json',result)
    print({k:v for k,v in result.items() if k!='points'},flush=True)


class CaptureInversePartner(CapturePartner, InversePartner):
    """Latch actual mechanically verified candidate exits, not planner scores."""


def followup():
    """Re-measure the first four assigned high pairs without issuing anything new."""
    p=checked(); t=_read(TAPES)
    if [q['card'] for q in t['pairs']]!=p['cards']:
        raise ValueError('Finish planned pairs first')
    records=[]
    with centered(p['ready']),closing(stock.arena()) as a,closing(stock.arena()) as b:
        a.partner=CapturePartner(a,fallback=True)
        b.partner=CaptureInversePartner(b,fallback=True)
        for item in [q for q in t['pairs'] if q['card']['atlas_stratum']=='high_new'][:4]:
            c=item['card']; groups={}
            for k,w in (('stock',a),('inverse',b)):
                w.partner.trace=[]
                with patch.object(mechanics,'_flight_approx',rank.approximate):
                    factual=station.play(w,c,p['shots'][str(c['id'])])
                if any(digest_json(factual[j])!=digest_json(item[k][j]) for j in ('actions','events','placements')):
                    raise ValueError('Physical followup failed exact paired replay')
                rr=[]
                for pos,v,spin,sec,aim,min_y in w.partner.trace:
                    f=w.partner.flight
                    bt=bounce(f,(pos,v,spin),half_width=w.table_half_width,half_length=w.table_half_length)
                    path=f.outgoing(pos,v,spin,min(min_y,-1.85)); q=crossing(path,aim[1]);cell=tuple(map(int,sec[5:].split(',')))
                    lo,hi=stock.cell_bounds(cell); s=path[(path[:,2]>=lo[1])&(path[:,2]<hi[1])]
                    rr.append(dict(cell=list(cell),target=aim,bounce=bt.tolist() if bt is not None else None,
                               target_y_cross=q.tolist() if q is not None else None,
                               height_at_minimum_anywhere_in_shell=bool(len(s) and np.max(s[:,3])>=lo[2]),
                               max_z_in_shell=float(np.max(s[:,3])) if len(s) else None))
                groups[k]=rr
            records.append(dict(id=c['id'],candidates=groups))
    result={}
    for k in ('stock','inverse'):
        a=[o for q in records for o in q['candidates'][k]]
        opts=[o for o in a if o['target_y_cross'] is not None]
        quant=lambda v:np.quantile(v,[0,.5,1]).tolist() if len(v) else None
        result[k]=dict(candidates=len(a),has_depth=len(opts),
                       heights_at_target_y_m=quant([o['target_y_cross'][3] for o in opts]),
                       bounce_y_m=quant([o['bounce'][1] for o in a if o['bounce'] is not None]),
                       meets_minimum_height_in_target_depth_shell=sum(o['height_at_minimum_anywhere_in_shell'] for o in a))
    _write(ROOT/'matched-candidate-heights.json',dict(protocol_sha256=_hash(PLAN),summary=result,rows=records))
    print(result,flush=True)


if __name__=='__main__':
    a=ArgumentParser(description=__doc__);a.add_argument('stage',choices=('diagnose','seal','run','report','followup'))
    {'diagnose':diagnose,'seal':seal,'run':run,'report':report,'followup':followup}[a.parse_args().stage]()
