"""Commission middle-low later offers on intact real earned outbound balls."""
from argparse import ArgumentParser
from collections import Counter
from contextlib import closing, contextmanager, nullcontext
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import (tt311_low_practice_opponent as low, tt324_mixed_later_course as native,
               tt326_supported_left_course as previous)
from .tt19_view_full_game import digest_json
from .tt258_matched_receives import arrival
from .tt286_expanded_flight_audit import timed_path
from .tt4_transfer_trial import _hash, _read, _write

ROOT=Path('artifacts/tt335_middle_low_supply')
PLAN=ROOT/'protocol.json'
CAL=ROOT/'calibration.json.gz'
HELD=ROOT/'independent.json.gz'
SUMMARY=ROOT/'results.json'
RELEASE=ROOT/'commissioned-law.json'
ANCHORS=previous.ROOT/'middle-low-anchors.json'
OP=previous.OP
GAME=previous.g
ORIGINAL=native.ORDINARY
SEED=335021226
N=8
SHORT=2
# Actual stock-native patch families, not symmetric replicas and not target points in the deep proof band.
FAMILIES={'negative_inner':((-3,19,3),(-2,20,2)), 'centerward':((0,21,3),), 'positive_inner':((2,18,3),)}
PACE={'negative_inner':(2.82,3.62),'centerward':(3.05,3.78),'positive_inner':(2.74,3.57)}
JITTER=np.array([.019,.025,.014])
GEOMETRY=dict(depth=[-1.40,-1.55],x=[-.25,.25],z_max_exclusive=.9995)
CALIBRATION=(('tt287_ordinary_cell_learning/before',8030,7),
             ('tt297_frozen_reproduction/fifo',13390,7),
             ('tt307_carried_transfer/before',12799,7),
             ('tt307_carried_transfer/before',15161,26))
PREFIX=ROOT/'independent-stock-prefix.json.gz'
PREFIX_PLAN=ROOT/'independent-stock-prefix-plan.json'


def options(c,leg,fallback=True):
    """Independent continuous aims around three independently attained native route families."""
    original=ORIGINAL(c,leg,fallback); rg=np.random.default_rng([int(c['reply_seed']),int(leg),SEED,9]); offers=[]
    if not leg:return original
    phase=OP.atlas()
    for j,name in enumerate(rg.permutation(list(FAMILIES))):
        k=FAMILIES[name][int(rg.integers(len(FAMILIES[name])))]
        rows=phase.records[k]; p=sorted({r['program'] for r in rows}); group=p[int(rg.integers(len(p)))]; subset=[r for r in rows if r['program']==group]
        row=subset[int(rg.integers(len(subset)))]; pt=np.array(row['ball_center']); lo,hi=OP.cell_bounds(k)
        center=rg.uniform(np.maximum(lo,pt-JITTER),np.minimum(hi,pt+JITTER)).tolist()
        offers.append(dict(rank=j,sector='cell:'+','.join(map(str,k)),cell=list(k),stratum=f'tt335-middle-low-{name}',
                           target=[*center,float(rg.uniform(*PACE[name]))]))
    return offers+original[3:]


def menu(c,leg,fallback=True):
    """Proposed future practice only. Independent later draw, leaving pure ordinary openings intact."""
    if not leg or np.random.default_rng([int(c['reply_seed']),leg,SEED,81]).random()>=.60:
        return ORIGINAL(c,leg,fallback)
    return options(c,leg,fallback)


@contextmanager
def physically_supported_teacher(portfolio):
    """Original far body/solver. Additional whole-flight condition only on the three special options."""
    base=OP.CellPartner._outgoing
    def outgoing(self, p, v, w, min_y):
        path=base(self,p,v,w,min_y)
        req=self.requests[-1]
        if not len(path) or not req['sector'].startswith('cell:'):
            return path
        opt=next(o for o in req['portfolio'] if o['sector']==req['sector'] and o['target']==req['target'])
        if not opt['stratum'].startswith('tt335-middle-low-'):
            return path
        q=low.through(path,GEOMETRY)
        if q and q['low'] and q['right']:
            self.qualified[-1][-1]['tt335_projected_middle_low']=q
            return path
        # Keep the prior geometric count, but this alternative does not qualify as a teaching finalist.
        self.qualified.pop()
        return np.empty((0,7))
    with patch.object(OP,'portfolio',portfolio),patch.object(OP.CellPartner,'_outgoing',outgoing):
        yield


def find(tape,i):
    d=_read(tape); j=next(j for j,c in enumerate(d['cards']) if c['id']==i)
    return d['cards'][j],d['rows'][j],d['ready']


def feed_prefix(card,row,k):
    """The already scored preceding physical return supplies the later target's feed."""
    if k<1:raise ValueError('Only later offers can be commissioned')
    o=next((v for v in row['placements']['delivered'] if v['leg']==k-1),None)
    if not o or not o['near_landed']:return None
    h=next(e for e in row['events'] if e['kind']=='legal_return' and e['side']==1 and e['time']>o['near_bounce']['time'])
    n=int(np.ceil(h['time']/native.DT-1e-8))
    if len(row['actions'])<n:
        raise ValueError('Missing physical arm prefix up to earned legal landing')
    return dict(card=card,id=card['id'],leg=k,previous_own_legal_award=h,prefix_controls=n,
                input_before_paid=arrival(row['events'],o),commands_sha256=digest_json(row['actions'][:n]),
                source_native_prefix_sha256=digest_json([e for e in row['events'] if e['time']<=n*native.DT+1e-9]))


def checked():
    p=_read(PLAN)
    if any(_hash(Path(f))!=h for f,h in p['pins'].items()):raise ValueError('Sealed training, replay or route source changed')
    return p


def seal():
    if PLAN.exists():return checked()
    old=previous.checked(); course=low.pool; records=course.measured_launches(GAME.FEEDS)
    _,_,seeds,deny,bounds,_=course.reference.candidate_pool()
    history=sorted(set(GAME.manifests(before=335))|{Path('artifacts/tt332_rejoin_diagnostic/prospective.json')})
    disjoint={}
    for f in history:
        for c in GAME.fresh.records(_read(f)):
            i=c.get('id',c.get('release'))
            if i in records:deny.add(i)
            if f.parent.name.startswith(('tt331_','tt332_')) and i in records:disjoint.setdefault(str(f),set()).add(i)
            seeds.update(c[k] for k in ('seed','reply_seed') if isinstance(c.get(k),int))
    cases=[]; old_tapes=set(); banned=set().union(*disjoint.values()); documented=_read(ANCHORS)['groups']['paid_and_answered_at_actual_low_center']
    for name,i,k in CALIBRATION:
        f=Path('artifacts')/(name+'.json.gz'); old_tapes.add(f);c,r,ready=find(f,i);d=feed_prefix(c,r,k)
        if ready!=old['ready'] or d is None or i in banned:
            raise ValueError('Invalid or overlapping calibration receipt')
        ref=next(q for q in documented if q['id']==i and q['leg']==k)
        cases.append(dict(d,tape=str(f),known_original_low_xyz=ref['contact_center_xyz']))
        deny.add(i)
    if len({r['id'] for r in cases})!=len(cases):raise ValueError('Repeated calibration launch')
    phase=OP.atlas()
    widths=[]
    for lane,members in FAMILIES.items():
        for k in members:
            rr=phase.records[k];p=np.asarray([q['ball_center'] for q in rr]);t=np.asarray([q['lead_s'] for q in rr]);
            if len({q['program'] for q in rr})<2:raise ValueError('Aims lack independent physically attained stock routes')
            widths.append(dict(family=lane,cell=k,stock_programs=len(set(q['program'] for q in rr)),
                         actual_route_lead_range_s=[float(min(t)),float(max(t))],witness_xyz_extent=np.ptp(p,axis=0).tolist()))
    pool=course.eligible(records,deny,bounds);rng=np.random.default_rng(SEED)
    ordered=sorted(pool,key=lambda i:course.rotate(records[i])['pos_x']);ids=[int(x) for s in np.array_split(ordered,4) for x in rng.choice(s,2,replace=False)]
    rng.shuffle(ids)
    def seed():
        while (v:=int(rng.integers(1,2**30))) in seeds:continue
        seeds.add(v);return v
    cards=[dict(course.card(i,'full',j,seed()),opening='random',profile='reach',reply_seed=seed()) for j,i in enumerate(ids)]
    pins={str(f):_hash(f) for f in (ANCHORS,previous.PLAN,Path(__file__),Path(OP.__file__),GAME.FEEDS,native.SOURCE,
          GAME.weights(native.SOURCE),OP.ATLAS,OP.ROUTES,*OP.OFFER_SOURCES,*old_tapes,*map(Path,disjoint))}
    p=dict(schema='tt335-actual-later-middle-low-supply-1',pins=pins,ready=old['ready'],calibration=cases,
           assessment=cards,shots={str(i):course.rotate(records[i]) for i in ids},raw={str(i):records[i] for i in ids},
           excluded_recording_ids=sorted(deny),available=len(pool),regions=widths,geometry=GEOMETRY,
           method='Reissue distinct earned actual outgoing balls in original context. Keep the original portfolio and arm '
             'commands through preceding own legal landing. After release hold the last real stock reference. Change only the '
             'chosen later reply slots 0–2, with independent seeded variations and the untouched ordinary fallback suffix. '
             'Far body, clearance, net and table, nominal motion/time gates and scoring unchanged. Projected full middle-low '
             'is required in addition to prior stock route/timing gates. Credit only actual legal far deliveries with separate '
             'zero-extrapolation full middle-low path proof, independent reach timing and true physical contact. Later '
             'real near hits can censor the path. They never imply the rest was low.',
           primary='At least two actual new-slot strict full-depth middle-low deliveries on two different calibration launches '
             'are needed to open the eight independent original starts. Then require at least two actual shaped strict full-depth '
             'deliveries on distinct new launches, across two lateral receipt lanes, at least one more than unmodified ordinary, '
             'and no excess genuine far delivery failures. Keep all independent original no-feed and near misses. Never fit '
             'another family on the independent outcomes. No online training until after both supply gates. Replaying a '
             'prior paid prefix is eligibility for this conditional comparison, not an estimate of population reach or skill.')
    ROOT.mkdir(parents=True,exist_ok=True);_write(PLAN,p)
    print('TT335 sealed',[(x['id'],x['leg']) for x in cases],ids,flush=True)
    return p


def observe(p,row,case,role):
    c,i,k=case['card'],case['id'],case['leg']; n=case['prefix_controls']
    def chosen(c,j,fallback=True):
        return options(c,j,fallback) if j==k else ORIGINAL(c,j,fallback)
    scope=physically_supported_teacher(chosen) if role=='middle' else nullcontext()
    with scope,native.driver.enabled(),native.centered(p['ready']),closing(OP.arena()) as a:
        a.launch(row['shot'],card=c);a.partner.reset(seed=c['seed']);trace=native.Trace(a); issued=[]; start=process_time()
        with patch.object(a,'_contacts',trace.capture):
            for j in range(a.max_steps):
                u=row['actions'][j] if j<n else np.zeros(a.action_size)
                _,_,done,cap,_=a.exchange(u,np.zeros(5));issued.append(list(u))
                if done or cap or j>=n and a.rival_returns>=k+1 and a._last_hitter==1:break
        events=a.events; geom=a.point_placements(); ar=next((o for o in geom['delivered'] if o['leg']==k),None)
        previous_offer=next((o for o in geom['delivered'] if o['leg']==k-1),None)
        pre=[e for e in events if e['time']<=n*native.DT+1e-9]
        prefix_exact=not (not previous_offer or arrival(events,previous_offer)!=case['input_before_paid'] or
            digest_json(issued[:n])!=case['commands_sha256'] or
            digest_json(pre)!=case['source_native_prefix_sha256'] or
            digest_json(case['previous_own_legal_award']) not in {digest_json(e) for e in pre})
        for q in geom['requested']:
            if q['portfolio']!=(chosen if role=='middle' else ORIGINAL)(c,q['leg']):
                raise ValueError('Actual opponent used an unsealed or different portfolio')
        req=next((q for q in geom['requested'] if q['leg']==k),None)
        physically=next((x for x in trace.result(geom,events) if x['leg']==k),None)
        path=timed_path(trace,ar,events) if ar else np.empty((0,10)); z=low.through(path,GEOMETRY)
        h=ar['near_contact'] if ar else None; xyz=h['ball'] if h else None
        ok=bool(z and z['low'] and z['right']); piece=path[(-1.55<=path[:,2])&(path[:,2]<=-1.40)]
        reach=bool(physically and physically['tt324']['actual_timed_or_contact']);
        shape=bool(req and req['selected_index'] is not None and req['selected_index']<3 and role=='middle')
        if shape and ar and req['commit_time_s']>=ar['far_contact']['time']:
            raise ValueError('A target was selected after the actual stroke')
        contact=bool(xyz and -.25<=xyz[0]<=.25 and -1.55<=xyz[1]<=-1.40 and xyz[2]<1.)
        # For dominant lateral diversity use the measured midpoint, never requested targets or names.
        center=float(np.mean(z['x'])) if z else None
        band='center' if center is not None and abs(center)<.10 else 'negative' if center is not None and center<0 else 'positive' if center is not None else None
        return dict(id=i,leg=k,role=role,card=c,shot=row['shot'],prefix=case,legal_prior_feed=True,actual_prefix_exact=prefix_exact,
                    actual_legal_delivery=bool(ar),native_own_contact=xyz,peak_depth=None if z is None else z['z'][1],
                    strict_middle_full_depth=ok,strict_native_middle_contact=contact,actual_reach_witness=reach,
                    actual_middle_band=band,midpoint_x=center,selected_middle_option=shape,
                    chronologically_shaped_proven_middle=shape and ok and reach and prefix_exact,depth=z,
                    active_contact_censors_depth=bool(h and z is None and xyz[1]>-1.55),
                    measured_deep_vy_range=None if not len(piece) else [float(np.min(piece[:,5])),float(np.max(piece[:,5]))],
                    actual_target_request=req,actual_target_offer=ar,actual_target_trace=physically,
                    prior_outgoing_bounce=case['previous_own_legal_award'],
                    far_attempts=[r for r in a.partner.reports if r['leg']==k],
                    terminal_native=next((e for e in reversed(events) if e['kind'] in ('point','timeout','let')),None),
                    actions=issued,events=events,placements=geom,runtime_cpu_s=process_time()-start)


def summarize(rows,independent):
    z={k:Counter() for k in ('ordinary','middle')}; actual=[]
    for r in rows:
        v=z[r['role']];v['assigned']+=1
        if not r['legal_prior_feed']:
            v['no_paid_prefix']+=1;continue
        v['prior_feed_mismatch']+=not r['actual_prefix_exact']
        v['legal_prior_feed']+=1;v['eligible_far_failure']+=not r['actual_legal_delivery']
        for k in ('actual_legal_delivery','strict_middle_full_depth','strict_native_middle_contact','actual_reach_witness',
                  'selected_middle_option','chronologically_shaped_proven_middle','active_contact_censors_depth'):
            v[k]+=r[k]
        if r['chronologically_shaped_proven_middle']:
            actual.append(dict(id=r['id'],x=r['midpoint_x'],actual_band=r['actual_middle_band'],depth=r['depth']))
    opens=len({r['id'] for r in actual})>=2 and not any(v['prior_feed_mismatch'] for v in z.values())
    if independent:
        opens=opens and len({r['actual_band'] for r in actual})>=2 and z['middle']['strict_middle_full_depth']>z['ordinary']['strict_middle_full_depth'] \
             and z['middle']['eligible_far_failure']<=z['ordinary']['eligible_far_failure']
    return dict(counts={k:dict(v) for k,v in z.items()},actual_later_strict_native_shaped=actual,advance=bool(opens))


def pair_pass(file,cases,*,independent):
    p=checked(); rows=_read(file)['rows'] if file.exists() else []
    keys=[(q['case']['id'],r) for q in cases for r in ('ordinary','middle')]
    if [(r['id'],r['role']) for r in rows]!=keys[:len(rows)]:raise ValueError('Durable prefix of assignment differs')
    i=0
    for d in cases:
        case,row=d['case'],d['row']
        for role in ('ordinary','middle'):
            if i>=len(rows):
                q=(dict(id=case['id'],role=role,leg=1,legal_prior_feed=False,invited_card=case['card'],
                        actual_prefix_native_scores=[row['score']['learner'],row['score']['opponent']],
                        native_initial_endpoint=next((e for e in reversed(row['events']) if e['kind'] in ('point','let','timeout')),None))
                   if not case.get('previous_own_legal_award') else observe(p,row,case,role))
                rows.append(q);_write(file,dict(protocol_sha256=_hash(PLAN),rows=rows))
                print(file.stem,case['id'],role,q.get('actual_legal_delivery'),q.get('selected_middle_option'),q.get('depth'),flush=True)
            i+=1
    q=summarize(rows,independent);_write(file,dict(protocol_sha256=_hash(PLAN),rows=rows,summary=q));print(q,flush=True)
    return q


def cal():
    p=seal(); xs=[dict(case=q,row=find(Path(q['tape']),q['id'])[1]) for q in p['calibration']]
    return pair_pass(CAL,xs,independent=False)


def prefixes(p):
    deck=dict(assessment=p['assessment'],shots=p['shots'],cap=SHORT,protocol_sha256=_hash(PLAN))
    if PREFIX_PLAN.exists() and _read(PREFIX_PLAN)!=deck:raise ValueError('Independent original court assignment changed')
    if not PREFIX_PLAN.exists():_write(PREFIX_PLAN,deck)
    def feeds(f):
        if Path(f)!=GAME.FEEDS:raise ValueError('Wrong original feed source')
        return {int(k):v for k,v in deck['shots'].items()}
    with (patch.object(GAME.MP,'measured_launches',feeds),patch.object(GAME,'checked',lambda:deck),
          patch.object(GAME,'CAP',SHORT),native.driver.enabled()):
        GAME.evaluate(role='tt335-independent-ordinary-prefix',plan=PREFIX_PLAN,path=PREFIX,source=native.SOURCE,
                      draw_count=len(deck['assessment']))
    d=_read(PREFIX)
    if len(d['rows'])!=len(deck['assessment']) or d['cards']!=deck['assessment'] or d['cap']!=SHORT:
        raise ValueError('Incomplete or changed stock ordinary prefixes')
    return d


def independent():
    p=checked()
    if not CAL.exists() or not _read(CAL).get('summary',{}).get('advance'):
        raise ValueError('Do not open new starts without actual distinct later calibration deliveries')
    src=prefixes(p); d=[]
    for c,r in zip(src['cards'],src['rows'],strict=True):
        q=feed_prefix(c,r,1)
        d.append(dict(case=q or dict(id=c['id'],card=c),row=r))
    held=pair_pass(HELD,d,independent=True)
    if held['advance']:
        _write(RELEASE,dict(protocol_sha256=_hash(PLAN),calibration_sha256=_hash(CAL),independent_sha256=_hash(HELD),
                            law='tt335-middle_low_later_with_verified_independent_ingress',native_only=True))
    return held


def report():
    checked(); parts={}
    for k,f in (('calibration',CAL),('independent',HELD)):
        if not f.exists():continue
        q=_read(f)
        parts[k]=dict(input_sha256=_hash(f),summary=q['summary'],accepted=[dict(id=r['id'],leg=r['leg'],role=r['role'],
                       selected=r.get('selected_middle_option'),depth=r.get('depth'),actual_contact=r.get('native_own_contact')) for r in q['rows']])
    _write(SUMMARY,dict(protocol_sha256=_hash(PLAN),stages=parts,training_authorized=RELEASE.exists()))


if __name__=='__main__':
    a=ArgumentParser(description=__doc__);a.add_argument('stage',choices=('seal','cal','independent','report'));s=a.parse_args().stage
    {'seal':seal,'cal':cal,'independent':independent,'report':report}[s]()
