"""Commission true later middle-low through stock core/forward-low proposal generators."""
from argparse import ArgumentParser
from collections import Counter
from contextlib import closing, contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt335_middle_low_supply as base
from .tt19_view_full_game import digest_json
from .tt29_partner_fast import FastPracticePartner
from .tt4_transfer_trial import _hash,_read,_write

ROOT=Path('artifacts/tt338_natural_middle_low')
PLAN=ROOT/'protocol.json'
SCREEN=ROOT/'screen-recognition.json'
TAPES=ROOT/'independent.json.gz'
PREFIX=ROOT/'independent-stock-prefix.json.gz'
PREFIX_PLAN=ROOT/'independent-stock-prefix-plan.json'
RESULT=ROOT/'results.json'
RELEASE=ROOT/'commissioned-law.json'
SEED=338021226
OP=base.OP
FAMILIES=('core','forward_low','forward_low')
GENERATOR=OP.old.sector_sample


def proposals(c,leg,fallback=True):
    ordinary=base.ORIGINAL(c,leg,fallback)
    if not leg:return ordinary
    order=np.random.default_rng([int(c['reply_seed']),int(leg),SEED,4]).permutation(len(FAMILIES))
    replacement=[]
    for i,index in enumerate(order):
        s=FAMILIES[index]; draw=np.random.default_rng([int(c['reply_seed']),int(leg),SEED,23+int(index)])
        replacement.append(dict(rank=i,sector=s,stratum='tt338-native-'+s,target=GENERATOR(s,draw)))
    return replacement+ordinary[3:]


def any_timed_patch(path):
    """Stock positive witnesses with unchanged timing, signed approach and clearance gates."""
    for name in ('core','forward_low','left','right','high'):
        if (q:=OP.old.atlas().screen(path,name)) is not None:
            return dict(q,tt338_witness_law='stock_'+name)
    for k in OP.atlas().all:
        if (q:=OP.atlas().screen(path,k)) is not None:
            return dict(q,tt338_witness_law='stock_cell')
    return None


def deep(path):
    z=base.low.through(path,base.GEOMETRY)
    return z if z and z['low'] and z['right'] else None


def qualify(path):
    d=deep(path)
    if d is None:return None
    w=any_timed_patch(path)
    return dict(w,measured_slab=d) if w is not None else None


@contextmanager
def teacher(portfolio):
    old=OP.CellPartner._outgoing
    def outgoing(self,p,v,s,min_y):
        req=self.requests[-1]
        o=next(x for x in req['portfolio'] if x['sector']==req['sector'] and x['target']==req['target'])
        if not o.get('stratum','').startswith('tt338-native-'):
            return old(self,p,v,s,min_y)
        a=self.arena
        bb=OP.native_bounce(self.flight,(p,v,s),half_width=a.table_half_width,half_length=a.table_half_length)
        if bb is None:return np.empty((0,7))
        self.leg_native_bounces+=1
        path=FastPracticePartner._outgoing(self,p,v,s,min(min_y,-1.85))
        q=qualify(path)
        if q is None:return np.empty((0,7))
        self.leg_geometry+=1
        self.qualified.append((v.tolist(),s.tolist(),dict(q,predicted_bounce=bb.tolist())))
        return path
    with patch.object(OP,'portfolio',portfolio),patch.object(OP.CellPartner,'_outgoing',outgoing):
        yield


STOCK_TRACE=base.native.Trace


class Trace(STOCK_TRACE):
    def result(self,placements,events):
        result=super().result(placements,events)
        for t,o in zip(result,placements['delivered'],strict=True):
            path=base.timed_path(self,o,events)
            # Do not credit a simulated continuation past actual early near contact.
            q=qualify(path)
            t['tt338_actual_union_witness']=q
            if q:t['tt324']['actual_timed_or_contact']=True
        return result


def seal():
    if PLAN.exists():return checked()
    p=base.checked(); formerly=_read(base.CAL)
    if formerly['protocol_sha256']!=_hash(base.PLAN) or len(formerly['rows'])!=len(p['calibration'])*2:
        raise ValueError('Original read-only natural comparison is incomplete')
    pins=(base.PLAN,base.CAL,base.ANCHORS,base.native.SOURCE,base.GAME.weights(base.native.SOURCE),
          Path(__file__),Path(base.__file__),Path(OP.__file__),Path(OP.old.__file__),OP.ATLAS,OP.ROUTES,*OP.OFFER_SOURCES)
    d=dict(schema='tt338-preassigned-later-stock-emission-union',pins={str(f):_hash(f) for f in pins},
        frozen_invites=p['assessment'],calibration=p['calibration'],same_unopened_assignment_sha256=_hash(base.PLAN),
        shape='At the same chosen later reception replace only slots 0–2 with one original stock core and two original '
          'stock forward_low generators, independently seeded and shuffled without promised target repetition. Legal isolated '
          'native far bounce, same budget, same physical far blade, any previously independently supported correctly timed '
          'stock patch, and native full deep-low-middle projected path. No upstream selected-cell identity gate. No '
          'unrealized near body can change selection or witness timing. Slots 3 onward keep their old values and acceptance.',
        screen_gate='Recognize at least two distinct already generated genuine full-depth calibration receipts using a '
           'ball-only native continuation from their measured powered far separations. Classifications for the fixed four '
           'must agree with the time-stamped actual trajectories. No near motor state, future q, contact or score in the screen.',
        independent_gate='Play all eight same original still-unopened assignments in paired roles. Freeze identical original '
          'stock up to its first legal own award or actual terminal. No-feed successes and losses fixed in denominator. '
          'For valid feeds, require exact prior controls and physical records. The teacher is worth using only if >=2 distinct '
          'new-slot actual strict full middle-low receipts, >=1 net incremental strict receipt over ordinary, no extra missed '
          'legal far feeds, and no source mismatch. No cell parameter sweep. This is opponent supply, never learner training.')
    ROOT.mkdir(parents=True,exist_ok=True);_write(PLAN,d);return d


def checked():
    p=_read(PLAN)
    if any(_hash(Path(f))!=h for f,h in p['pins'].items()):raise ValueError('Changed fixed emission or evidence source')
    return p


def recognition():
    seal();p=base.checked();d=_read(base.CAL); out=[]
    with base.native.centered(p['ready']),closing(OP.arena()) as a:
        for r in d['rows']:
            if r['role']!='ordinary':continue
            o=r['actual_target_offer'];events=r['events']
            sep=next(e for e in events if e['kind']=='separation' and e.get('collider')=='rival_racket'
                     and o['far_contact']['time']<=e['time']<=o['near_bounce']['time'])
            depart=tuple(np.asarray(sep[k]) for k in ('ball','velocity','spin'))
            bounced=OP.native_bounce(a.partner.flight,depart,half_width=a.table_half_width,half_length=a.table_half_length)
            path=FastPracticePartner._outgoing(a.partner,*depart,-1.85) if bounced is not None else np.empty((0,7))
            proof=qualify(path)
            actual=bool(r['strict_middle_full_depth'] and r['actual_reach_witness'])
            difference=(float(np.max(abs(np.asarray([proof['measured_slab']['x'],proof['measured_slab']['z']])-
                                       np.asarray([r['depth']['x'],r['depth']['z']])))) if proof and actual else None)
            _,n,_=base.find(Path(next(c['tape'] for c in p['calibration'] if c['id']==r['id'])),r['id'])
            orig=next(x for x in n['placements']['delivered'] if x['leg']==r['leg'])
            match=base.arrival(n['events'],orig)==base.arrival(events,o)
            out.append(dict(id=r['id'],leg=r['leg'],seen_actual_strict=actual,qualified_isolated=bool(proof),
                            matches_original_moving_native_tape=match,original_actually_paid=orig['near_landed'],
                            isolated_ball_depth=deep(path),actually_observed_depth=r['depth'],timed_patch=proof,
                            max_low_depth_extrema_difference_m=difference,actual_far_separation=sep))
    successes=[r['id'] for r in out if r['seen_actual_strict'] and r['qualified_isolated'] and r['matches_original_moving_native_tape']]
    ok=len(set(successes))>=2 and all(r['qualified_isolated']==r['seen_actual_strict'] for r in out)
    _write(SCREEN,dict(protocol_sha256=_hash(PLAN),successes=successes,rows=out,advance=ok))
    print([(r['id'],r['seen_actual_strict'],r['qualified_isolated'],r['max_low_depth_extrema_difference_m']) for r in out],ok,flush=True)
    return ok


def read_summary(rows):
    cases={r['id'] for r in rows if r.get('chronologically_shaped_proven_middle') and r['role']=='middle'}
    z=base.summarize(rows,False); rolls=z['counts']
    a,b=rolls['ordinary'],rolls['middle']
    ok=(len(cases)>=2 and not (a.get('prior_feed_mismatch') or b.get('prior_feed_mismatch')) and
        b.get('strict_middle_full_depth',0)>a.get('strict_middle_full_depth',0) and
        b.get('eligible_far_failure',0)<=a.get('eligible_far_failure',0))
    stage=Counter()
    for r in rows:
        if r['role']!='middle' or not r.get('legal_prior_feed'):continue
        for p in r['far_attempts']:
            for i in p['portfolio_checks']:
                if i['rank']>=3:continue
                stage['planning_attempts']+=1
                for k in ('windows','verified','isolated_legal_bounces','same_sector_geometry','qualified','accepted'):
                    stage[k]+=i[k]
    return dict(z,advance=bool(ok),special_slot_stages=dict(stage))


def commission():
    p=checked();sc=_read(SCREEN); b=base.checked()
    if sc['protocol_sha256']!=_hash(PLAN) or not sc['advance']:
        raise ValueError('Physical screen did not recognize the preassigned native examples')
    if b['assessment']!=p['frozen_invites']:raise ValueError('Do not change the eight independently assigned starts')
    with patch.object(base,'PREFIX',PREFIX),patch.object(base,'PREFIX_PLAN',PREFIX_PLAN):
        d=base.prefixes(b)
    cases=[(c,r,base.feed_prefix(c,r,1)) for c,r in zip(d['cards'],d['rows'],strict=True)]
    rows=_read(TAPES)['rows'] if TAPES.exists() else []
    keys=[(c['id'],role) for c,_,_ in cases for role in ('ordinary','middle')]
    if [(r['id'],r['role']) for r in rows]!=keys[:len(rows)]:raise ValueError('Prefix cannot change the paired role assignment')
    if TAPES.exists() and _read(TAPES)['protocol_sha256']!=_hash(PLAN):raise ValueError('Different commissioned law')
    for c,r,case in cases:
        for role in ('ordinary','middle'):
            if keys.index((c['id'],role))<len(rows):continue
            if case is None:
                x=dict(id=c['id'],role=role,legal_prior_feed=False,stock_prefix_score=[r['score']['learner'],r['score']['opponent']],
                       stock_endpoint=next((e for e in reversed(r['events']) if e['kind'] in ('point','let','timeout')),None),
                       stock_prefix_actual_near_receipts=len(r['placements']['delivered']))
            else:
                with patch.object(base,'options',proposals),patch.object(base,'physically_supported_teacher',teacher),\
                     patch.object(base.native,'Trace',Trace):x=base.observe(b,r,case,role)
            rows.append(x);_write(TAPES,dict(protocol_sha256=_hash(PLAN),source_prefix_sha256=_hash(PREFIX),rows=rows))
            print(c['id'],role,x.get('actual_legal_delivery'),x.get('selected_middle_option'),x.get('depth'),flush=True)
    summary=read_summary(rows)
    _write(RESULT,dict(plan_sha256=_hash(PLAN),screen_sha256=_hash(SCREEN),native_tape_sha256=_hash(TAPES),summary=summary))
    if summary['advance']:
        _write(RELEASE,dict(protocol_sha256=_hash(PLAN),screen_sha256=_hash(SCREEN),physical_sha256=_hash(TAPES),summary=summary))
    print(summary,flush=True)
    return summary


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__);parser.add_argument('stage',choices=('seal','recognize','commission'));s=parser.parse_args().stage
    {'seal':seal,'recognize':recognition,'commission':commission}[s]()
