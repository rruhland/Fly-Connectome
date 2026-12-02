"""Brief randomized inner/wide practice, then ordinary TT273 full points."""
from argparse import ArgumentParser, Namespace
from collections import Counter
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import numpy as np

from . import tt287_ordinary_cell_learning as normal
from . import tt256_reachable_opponent as inner, tt261_sector_opponent as core, tt273_cell_opponent as wide
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash, _read, _write
from .tt109_course_gzip import CourseGzip
from .tt120_native_continuation import ContinuePlayer


ROOT=Path('artifacts/tt290_interleaved_curriculum')
PLAN,LIVE,BOUNDARY,HELD=(ROOT/n for n in ('protocol.json','live.json.gz','training-boundary.json','held.json.gz'))
MIN_TOTAL, MIN_WIDE, MIN_WIDE_STARTS=64,32,2
EARLY_TOTAL, EARLY_POINTS, INNER_REQUEST_CAP=16,4,8
SEED=290021226
ORIGINAL=wide.portfolio
CORE, WIDE='inner','wide'


def seal():
    if PLAN.exists():
        return checked()
    p=normal.checked()
    if (p['dose']!=MIN_TOTAL or p['normal_cap']!=normal.CAP or len(p['assessment'])!=12
            or tuple(inner.BOUNDS)!=tuple(core.CORE_AIM)):
        raise ValueError('Same ordinary point envelope or inner source law not available')
    pinned=(normal.PLAN,normal.SOURCE,normal.weights(normal.SOURCE),normal.FEEDS,inner.ATLAS,wide.ATLAS,wide.ROUTES,
            *wide.OFFER_SOURCES,normal.MP.BANK,normal.COURSE.OPTIC,Path(inner.__file__),Path(core.__file__),Path(wide.__file__),
            Path(normal.__file__),Path(__file__))
    d=dict(schema='tt290-early-interleaved-inner-wide-v1',assessment=p['assessment'],practice=p['practice'],
           cap=p['normal_cap'],seed=SEED,start_serial=p['start_serial'],source_digest=p['source_digest'],
           inputs={str(q):_hash(q) for q in pinned},paired_roster_and_measurement_sha256=p['allocated_measurement_sha256'],
           phase_parameters=dict(early_at_most_starts=EARLY_POINTS,early_at_most_boundary_resolved=EARLY_TOTAL,
                                 nominal_inner_probability=.25,max_inner_requests=INNER_REQUEST_CAP,
                                 min_total_resolved=MIN_TOTAL,min_wholly_wide_resolved=MIN_WIDE,
                                 min_wholly_wide_starts=MIN_WIDE_STARTS),
           policy='Same attained post40, same entire sealed TT287 practice reserve and exam. One actual legal near '
                  'reward mechanism. Within each early whole point, independently coin a quarter of the far '
                  'physical reception indices toward a single TT256 inner-core target on its existing qualified '
                  'flight law. No substitute for that inner target, no lane or teacher to the near learner. '
                  'Use the exact ordinary wide TT273 portfolio on all other requests. Count attempted inner '
                  'requests, not delivered or paid, against the whole-course ceiling of eight. Open the purely '
                  'wide phase after the completed point reaching sixteen resolved actual offers or four starts, '
                  'whichever first. Final stop at a completed natural or ordinary-cap point once >=64 resolved '
                  'receives, >=32 wholly wide-phase resolved, and >=2 wholly wide-phase starts. No discard or '
                  'additional start because of score. An exhausted reserve is explicitly non-matched. Evaluate '
                  'the sole frozen exit exactly once on unchanged wide TT273. Do not rerun comparator endpoints.',
           estimand='Single-history nominal-offset contrast of actual full-point curricula, same starting state, '
                    'assigned streams, and nominal total dose. Natural completion, distinct starts, resolved '
                    'overshoot and treatment difficulty are reported, not post-matched. Training mechanism only '
                    'gets credit for actual qualified, paid transitions. An observed held score increase alone '
                    'cannot establish which transition or memory caused it.')
    ROOT.mkdir(parents=True,exist_ok=True)
    _write(PLAN,d)
    return d


def checked():
    p=_read(PLAN)
    if any(_hash(Path(k))!=v for k,v in p['inputs'].items()):
        raise ValueError('Training and exam implementation changed after prospective seal')
    q=normal.checked()
    if p['assessment']!=q['assessment'] or p['practice']!=q['practice']:
        raise ValueError('Curriculum changed the existing blinded paired assignment')
    return p


def inner_coin(card,leg):
    s=card['seed'] if not leg else card['reply_seed']
    return bool(np.random.default_rng([SEED,int(s),leg]).integers(4)==0)


def menu(card,leg,budget,fallback=True):
    if budget and inner_coin(card,leg) and sum(inner_coin(card,j) for j in range(leg))<budget:
        # One actual native target. CellPartner's existing core path requires
        # exactly the certified TT256 inner atlas, with no cell or sector fallback.
        return [dict(rank=0,sector='core',stratum='inner_tt256',target=list(inner.draw(card,leg)),
                     lesson_profile=CORE)]
    return ORIGINAL(card,leg,fallback)


def progress(rows):
    total=sum(r['tt290']['resolved'] for r in rows)
    pure=[r for r in rows if r['tt290']['phase']==WIDE]
    return (total,sum(r['tt290']['resolved'] for r in pure),len(pure),
            sum(r['tt290']['inner_requests'] for r in rows))


def point_phase(n,total):
    return 'mixed' if n<EARLY_POINTS and total<EARLY_TOTAL else WIDE


def finished(t,w,starts):
    return t>=MIN_TOTAL and w>=MIN_WIDE and starts>=MIN_WIDE_STARTS


def failure_and_profile(row,phase,budget):
    req=row['placements']['requested']; cards=row['placements']['card']; delivered=row['placements']['delivered']
    actual={o['leg']:o for o in delivered}; events=row['events']; requests=[]
    for j,q in enumerate(req):
        p=menu(cards,j,budget)
        if (q['leg']!=j or q['portfolio']!=p or q['target']!=p[0]['target']
                or q['draw']!=wide.PROFILE or (phase==WIDE and p[0].get('lesson_profile')==CORE)):
            raise ValueError('Curriculum made a second request or changed the authorized ordinary reply')
        right=req[j+1]['time_s'] if j+1<len(req) else float('inf')
        fed=any(e['kind']=='legal_return' and e['side']==1 and q['time_s']<=e['time']<right for e in events)
        scoped=q['portfolio'][0].get('lesson_profile',WIDE)
        requests.append(dict(leg=j,profile=scoped,legal_feed=fed,actual=j in actual,
                             selected=q['selected_sector'],chosen=q['selected_index'],
                             paid=bool(j in actual and actual[j]['near_landed'])))
    return requests


def inner_hits(trace,row,requests):
    openings=row['placements']['delivered']
    q={a['leg']:a for a in openings}
    results=[]
    for r in requests:
        i=r['leg']
        if r['profile']!=CORE or i not in q:
            continue
        ball=q[i]; t=ball['near_contact']['time'] if ball['near_contact'] else np.inf
        e=next(a for a in row['events'] if a['kind']=='separation' and a.get('collider')=='rival_racket'
               and ball['far_contact']['time']<=a['time']<=ball['near_bounce']['time'])
        k=np.asarray(trace.paths[i+1],dtype=float).reshape(-1,10)
        k=k[k[:,0]<t-1e-9].copy()
        k[:,0]-=e['time']
        proof=inner.load_atlas().screen(k)
        results.append(dict(leg=i,proof=proof,early_blade_contact=bool(ball['near_contact'] and not proof),
                            unresolved_actual_path=not (proof or ball['near_contact'])))
    return results


class DoseClosed(Exception):
    pass


def run_training():
    p=checked(); orig=normal.MP.play
    old=_read(LIVE)['rows'] if LIVE.exists() else []
    cursor=len(old)
    total,w_total,w_starts,inner_count=progress(old)
    policy_at_start={}

    def interleave(c,leg,fallback=True):
        # This private opponent closure uses prepoint course counts and an
        # independently keyed draw, never a learner action for filtering.
        return menu(c,leg,policy_at_start[c['id']],fallback)

    if not finished(total,w_total,w_starts) and cursor<len(p['practice']):
        def game(*a,**k):
            nonlocal cursor,total,w_total,w_starts,inner_count
            if finished(total,w_total,w_starts):
                raise DoseClosed
            c,m=a[7],a[10]
            if p['practice'][cursor]!=c or m.serial!=p['start_serial']+cursor:
                raise ValueError('Training changed the achieved physical chronology')
            phase=point_phase(cursor,total)
            budget=INNER_REQUEST_CAP-inner_count if phase=='mixed' else 0
            policy_at_start[c['id']]=budget
            trace=normal.active.Trace(a[0]); stamp=monotonic()
            with patch.object(a[0],'_contacts',trace.capture):
                r=orig(*a,**k)
            length=normal.resolved(r); profile=failure_and_profile(r,phase,budget)
            r['tt278']=trace.result(r['placements'],r['events'])
            if len(r['tt278'])!=length['legal_offers']:
                raise ValueError('Native observer differs from physical receipt')
            proof=inner_hits(trace,r,profile)
            added=sum(w['profile']==CORE for w in profile)
            if inner_count+added>INNER_REQUEST_CAP:
                raise ValueError('Exceeded prospective *requested* inner cap')
            cursor+=1; inner_count+=added; total+=length['resolved']
            if phase==WIDE:
                w_total+=length['resolved']; w_starts+=1
            r['tt290']=dict(length,phase=phase,ordinal=cursor,inner_budget_at_start=budget,inner_requests=added,
                            cumulative_resolved=total,pure_wide_resolved=w_total,pure_wide_starts=w_starts,
                            cumulative_inner_requests=inner_count,requests=profile,inner_actual_proof=proof,
                            wall_s=monotonic()-stamp)
            print('TT290 practice',cursor,c['id'],phase,r['score']['learner'],r['score']['opponent'],
                  'inner',inner_count,'total',total,'pure',w_total,w_starts,flush=True)
            return r

        args=Namespace(n=len(p['practice']),mode='live',deck='practice',cap=p['cap'],feeds=normal.FEEDS,resume=LIVE.exists())
        try:
            with (patch.object(normal.GAME,'full',wide),patch.object(wide,'portfolio',interleave),
                  patch.object(normal.MP,'play',game),patch.object(normal.COURSE,'_checkpoint_writer',lambda _a:CourseGzip())):
                normal.GAME.evaluate(args,normal.SOURCE,PLAN,LIVE,'full',ContinuePlayer)
        except DoseClosed:
            pass
    emit_boundary()


def emit_boundary():
    p=checked(); h=_read(LIVE); rows=h['rows']
    total,w_total,w_starts,inner_count=progress(rows)
    if not finished(total,w_total,w_starts) and len(rows)!=len(p['practice']):
        raise ValueError('Practice still open; not an exam checkpoint')
    state=p['source_digest']
    for r in rows:
        if r['memory']['before']!=state:
            raise ValueError('Practice motor memory reset')
        state=r['memory']['after']
    with np.load(normal.weights(LIVE)) as f:
        serial=int(f['serial'])
    if (h['plan_sha256']!=_hash(PLAN) or h['carry_sha256']!=_hash(normal.SOURCE)
            or h['checkpoint_sha256']!=_hash(normal.weights(LIVE)) or serial!=p['start_serial']+len(rows)):
        raise ValueError('The physical point boundary and preserved weights differ')
    d=dict(protocol=_hash(PLAN),tape_sha256=_hash(LIVE),weights_sha256=_hash(normal.weights(LIVE)),
           actual_starts=len(rows),resolved=total,nominal_overrun=max(0,total-MIN_TOTAL),
           pure_wide_resolved=w_total,pure_wide_starts=w_starts,inner_requests=inner_count,
           inner_actual=sum(x['profile']==CORE and x['actual'] for r in rows for x in r['tt290']['requests']),
           reached=finished(total,w_total,w_starts),memory=state,serial=serial)
    if BOUNDARY.exists() and _read(BOUNDARY)!=d:
        raise ValueError('A completed attained exit bank cannot be revised')
    _write(BOUNDARY,d)
    print('TT290 boundary',d,flush=True)


def exam():
    p=checked(); emit_boundary()
    normal.evaluate(role='bridge_exit',plan=PLAN,path=HELD,source=LIVE,draw_count=len(p['assessment']))


if __name__=='__main__':
    a=ArgumentParser(description=__doc__)
    a.add_argument('stage',choices=('seal','train','exam'))
    {'seal':seal,'train':run_training,'exam':exam}[a.parse_args().stage]()
