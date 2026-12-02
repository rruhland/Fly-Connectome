"""Blind stationary invitation followed by exact first answers from three frozen banks."""
from argparse import ArgumentParser
from collections import Counter
from contextlib import closing
from pathlib import Path
import re
from unittest.mock import patch

import numpy as np

from . import tt314_low_course as course, tt319_focused_practice as focused
from . import tt316_native_driver as fast
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash, _read, _write
from .tt31_curriculum import card
from .tt49_cumulative_memory import load_rows
from .tt258_matched_receives import arrival

ROOT=Path('artifacts/tt325_local_motor_transfer')
PLAN=ROOT/'protocol.json'
STATIONARY=ROOT/'stationary.json.gz'
SELECTION=ROOT/'geometry-only.json'
ASSESSMENT=ROOT/'assessment-plan.json'
RESULT=ROOT/'results.json'
T=course.commission
P=T.pool
G=course.game
CAP,INVITATIONS,MAX_NEAR,MAX_OUTSIDE=3,48,4,2
SEED=325021226
ANCHORS={11429:'whole',11799:'focused'}
BANKS={'entry':course.SOURCE,'whole':course.tape('live'),'focused':focused.LIVE}
DEPTH=-1.10
SCALES=np.array([.050,.025,.35,.50,.40])
RADIUS,MIN_DIFF,OUTSIDE=2.45,.60,3.20


def crossing(path,y=DEPTH):
    a=np.asarray(path,dtype=float)
    if a.ndim!=2 or a.shape[1]!=10 or len(a)<2:
        return None
    k=np.flatnonzero((a[:-1,2]>=y)&(a[1:,2]<y)&(np.diff(a[:,0])<.008))
    if len(k)!=1:
        return None
    i=k[0];f=(y-a[i,2])/(a[i+1,2]-a[i,2])
    return a[i]+f*(a[i+1]-a[i])


def comparison(c,anchor):
    delta=np.asarray(c)-np.asarray(anchor)
    z=delta[[1,3,4,5,6]]/SCALES
    d=float(np.linalg.norm(z))
    return dict(distance=d,visible_state_difference=z.tolist(),relative_far_departure_time_difference=delta[0],
                spin_difference=delta[7:].tolist(),nontrivial=bool(d>=MIN_DIFF and max(abs(z))>=.50))


def manifests():
    names=re.compile(r'^tt(\d+)(?:_|$)')
    for folder in sorted(Path('artifacts').iterdir()):
        m=names.match(folder.name)
        if not m or not folder.is_dir() or int(m[1])==325:
            continue
        for f in sorted(folder.rglob('*.json')):
            if ('protocol' in f.stem or f.stem.endswith('-plan') or f.name in
                    ('allocation.json','next-reserve.json','design.json','plan.json')):
                yield f


def checked():
    p=_read(PLAN)
    if any(_hash(Path(f))!=h for f,h in p['pins'].items()):
        raise ValueError('Pinned plant, bank, camera, or past anchor changed')
    if (p['metric']['plane_m']!=DEPTH or p['metric']['scales']!=SCALES.tolist() or
            p['metric']['radius']!=RADIUS or p['metric']['minimum_delta']!=MIN_DIFF or
            p['metric']['off_radius_at_least']!=OUTSIDE or p['maximum_near_per_anchor']!=MAX_NEAR
            or p['maximum_off_radius']!=MAX_OUTSIDE):
        raise ValueError('Geometry-only analysis no longer equals the sealed metric')
    return p


def seal():
    if PLAN.exists():
        return checked()
    trainer=course.checked(course.PLAN)
    p=T.seal()
    records=P.measured_launches(P.reference.FEEDS)
    _,_,seeds,denied,bounds,_=P.reference.candidate_pool()
    prior_paths={}
    for f in manifests():
        d=_read(f)
        # Do not recurse through previous historical digest maps. Their keys
        # refer to the same actual allocation files already scanned here.
        for v in G.fresh.records(d):
            i=v.get('id',v.get('release'))
            if i in records:
                denied.add(i)
            seeds.update(v[k] for k in ('seed','reply_seed') if isinstance(v.get(k),int))
        prior_paths[str(f)]=_hash(f)
    # Same original rotated recording population as TT311 / TT315, entirely
    # disjoint from TT318/324/326 even-residue concurrent reserves.
    pool=[i for i in P.eligible(records,denied,bounds) if i%2]
    if len(pool)<INVITATIONS:
        raise ValueError('Do not shrink or refill the independently allocated invitation roster')
    rng=np.random.default_rng(SEED)
    def new_seed():
        while (x:=int(rng.integers(1,2**30))) in seeds:
            continue
        seeds.add(x)
        return x
    ids=[int(i) for i in rng.choice(pool,INVITATIONS,replace=False)]
    cards=[dict(card(i,'full',j,new_seed()),opening='random',profile='reach',reply_seed=new_seed()) for j,i in enumerate(ids)]
    anchors={}
    station=_read(course.COMMISSION)
    first={x['card']['id']:x['incoming_sha256'] for x in trainer['first']}
    for i,role in ANCHORS.items():
        r=next(q for q in station['rows'] if q['card']['id']==i)
        v=crossing(r['observations'][0]['path'])
        h=arrival(r['events'],r['placements']['delivered'][0])
        if h!=first[i] or v is None:
            raise ValueError('Anchor does not identify an exact commissioned learned arrival')
        anchors[str(i)]=dict(designated_head=role,actual_arrival=h,physical_state=v.tolist(),
                             selected_native_shot=r['observations'][0]['selected'])
    for f in BANKS.values():
        if len(load_rows(f))!=768:
            raise ValueError('Need the three attained 768-row checkpoints')
    pins=(*BANKS.values(),*(G.weights(f) for f in BANKS.values()),course.PLAN,focused.PLAN,
          course.COMMISSION,focused.ROOT/'retest'/'results.json',T.PLAN,P.reference.FEEDS,
          Path(T.__file__),Path(T.native.__file__),Path(G.GAME.__file__),Path(G.MP.__file__),
          Path(G.opponent.__file__),G.opponent.ATLAS,G.opponent.ROUTES,*G.opponent.OFFER_SOURCES,
          G.MP.BANK,G.COURSE.OPTIC,Path(fast.__file__),Path(fast.__file__).with_name('tt316_exact_far_drive.cpp'))
    output=dict(schema='tt325-release-disjoint-local-native-transfer-v1',seed=SEED,ready=p['ready'],cap=CAP,
                cards=cards,raw_recording={str(i):records[i] for i in ids},shots={str(i):P.rotate(records[i]) for i in ids},
                historical_manifest_hashes=prior_paths,remaining_eligible=len(pool),
                envelope={k:p[k] for k in ('depth','x','z_max_exclusive')},anchors=anchors,
                metric=dict(plane_m=DEPTH,fields=['x','z','vx','vy','vz'],scales=SCALES.tolist(),radius=RADIUS,
                     minimum_delta=MIN_DIFF,minimum_component=.50,off_radius_at_least=OUTSIDE),
                maximum_near_per_anchor=MAX_NEAR,maximum_off_radius=MAX_OUTSIDE,
                pins={str(f):_hash(f) for f in pins},
                selection='All 48 invitations once, existing TT311 portfolio, stationary stock arm. '
                          'Select only true low-right inbound paths across the independent depth slab with an '
                          'unambiguous physical crossing at y=-1.10 m. Assign each trial to its closer anchor '
                          'using L2 normalized actual x,z,vx,vy,vz. In radius and nontrivially displaced, nearest '
                          'four distinct launches per anchor. Separately choose the nearest two eligible rolls '
                          'outside the wider control radius. Ties use invitation order. Do this before any '
                          'of the three active frozen banks sees a ball.',
                advance='A claimed local gain requires a matched physical arrival, an actual legal own return '
                        'and a powered legal far reply where entry missed the opening. A specialization '
                        'additionally requires the other learned head to miss. Two independent treated '
                        'launch records per anchor are the minimum to justify an actual learned selector. '
                        'An oracle union is an availability ceiling, never a deployed success measure. '
                        'No refilling, routing, mid-game learning, or favorable second pass.')
    ROOT.mkdir(exist_ok=True,parents=True)
    _write(PLAN,output)
    print('TT325 sealed',len(pool),ids,flush=True)
    return output


def stationary():
    p=seal()
    d=_read(STATIONARY) if STATIONARY.exists() else dict(protocol_sha256=_hash(PLAN),rows=[])
    if d['protocol_sha256']!=_hash(PLAN) or [v['card'] for v in d['rows']]!=p['cards'][:len(d['rows'])]:
        raise ValueError('Wrong ongoing stationary invitation tape')
    if len(d['rows'])==INVITATIONS:
        return d
    with (patch.object(T.native.op,'portfolio',T.menu),T.native.centered(p['ready']),
          closing(T.native.op.arena()) as a):
        for c in p['cards'][len(d['rows']):]:
            r=T.native.play(a,c,p['shots'][str(c['id'])])
            d['rows'].append(r);_write(STATIONARY,d)
            print('stationary',len(d['rows']),c['id'],r['reason'],flush=True)
    return d


def invitation(r,p):
    c=r['card']
    q=r['observations'][0] if r['observations'] else {}
    offer=next((v for v in r['placements']['delivered'] if v['leg']==0),None)
    feed=any(e['kind']=='legal_return' and e['side']==1 for e in r['events'])
    d=dict(id=c['id'],ordinal=c['index'],feed=feed,delivery=offer is not None,terminal=r['reason'])
    if offer is None:
        d['status']='failed_far_delivery' if feed else 'no_legal_initial_feed'
        return d
    path=q['path']; deep=T.through(path,p['envelope'])
    x=crossing(path)
    d.update(deep=deep,actual_arrival=arrival(r['events'],offer),contact_censored=q['contact_censored'],
             physical_state=x.tolist() if x is not None else None,selected_native_shot=q['selected'])
    if not deep or not deep['low'] or not deep['right']:
        d['status']='outside_low_slab_or_censored'
        return d
    if x is None:
        d['status']='no_unique_post_bounce_common_plane'
        return d
    ds={k:comparison(x,v['physical_state']) for k,v in p['anchors'].items()}
    closest=min(ds,key=lambda k:(ds[k]['distance'],int(k)))
    n=ds[closest]
    kind=('near' if n['distance']<=RADIUS and n['nontrivial'] else
          'too_close' if n['distance']<=RADIUS else
          'outside_control' if n['distance']>=OUTSIDE else 'off_radius')
    deeper=crossing(path,-1.40)
    d.update(status=kind,assigned_anchor=int(closest),distances=ds,
             actual_deeper_state=deeper.tolist() if deeper is not None else None)
    return d


def select():
    p=seal();data=_read(STATIONARY)
    if (len(p['cards'])!=INVITATIONS or [r['card'] for r in data['rows']]!=p['cards'] or
            data['protocol_sha256']!=_hash(PLAN) or any(r['shot']!=p['shots'][str(r['card']['id'])] for r in data['rows'])):
        raise ValueError('Selection requires the complete independent stationary pool')
    rows=[invitation(r,p) for r in data['rows']]
    def nearest(v):
        return v['distances'][str(v['assigned_anchor'])]['distance'],v['ordinal']
    chosen=[]
    for a in ANCHORS:
        block=sorted([v for v in rows if v['status']=='near' and v['assigned_anchor']==a],key=nearest)
        chosen.extend(block[:MAX_NEAR])
    chosen.extend(sorted([v for v in rows if v['status']=='outside_control'],key=nearest)[:MAX_OUTSIDE])
    ids={r['id'] for r in chosen}
    d=dict(protocol_sha256=_hash(PLAN),stationary_sha256=_hash(STATIONARY),rows=rows,
           eligibility_counts=Counter(r['status'] for r in rows),chosen=chosen,chosen_local_count={
               a:sum(q['assigned_anchor']==a and q['status']=='near' for q in chosen) for a in ANCHORS})
    a=dict(parent=_hash(PLAN),physical_selection=digest_json(d),assessment=[c for c in p['cards'] if c['id'] in ids],
           shots={str(i):p['shots'][str(i)] for i in sorted(ids)},cap=CAP)
    for f,v in ((SELECTION,d),(ASSESSMENT,a)):
        if f.exists() and digest_json(_read(f))!=digest_json(v):
            raise ValueError('Frozen geometry-only decision changed')
        if not f.exists():
            _write(f,v)
    print('TT325 geometry lock',d['eligibility_counts'],[(q['id'],q['status'],q['assigned_anchor']) for q in chosen],flush=True)
    return d,a


def play(role):
    p=seal(); d,setup=select()
    if not any(r['status']=='near' for r in d['chosen']):
        raise ValueError('Inconclusive physical delivery: no local neighbors to test')
    def measurements(path):
        if Path(path)!=G.FEEDS:
            raise ValueError('Wrong physical source')
        return {int(i):x for i,x in setup['shots'].items()}
    output=ROOT/(role+'.json.gz')
    with (patch.object(G,'checked',lambda:setup),patch.object(G,'CAP',CAP),
          patch.object(G.MP,'measured_launches',measurements),patch.object(G.opponent,'portfolio',T.menu),
          fast.enabled()):
        G.evaluate(role=role,plan=ASSESSMENT,path=output,source=BANKS[role],draw_count=len(setup['assessment']))


def scored(c,r,reference,bank):
    if r['memory']['before']!=bank or r['memory']['after']!=bank or r['shot']!=reference['shot']:
        raise ValueError('Frozen checkpoint, card, or measured release changed')
    if any(req['portfolio']!=T.menu(c,j) for j,req in enumerate(r['placements']['requested'])):
        raise ValueError('Matched active point changed the low opening or ordinary reply law')
    q=course.exact_first(r,reference)
    deliveries=r['placements']['delivered']
    fst=next((v for v in deliveries if v['leg']==0),None)
    reply=next((v for v in deliveries if v['leg']==1),None)
    if r['score']['opponent']!=len(deliveries) or r['score']['learner']!=sum(bool(v['near_landed']) for v in deliveries):
        raise ValueError('Wrong first-answer accounting')
    if r['score']['learner']>1:
        raise ValueError('Ran into a distinct later action after the matched powered answer')
    return dict(same=q['same'],actual_arrival=q.get('actual_incoming_sha256'),
                paid=bool(fst and fst['near_landed']),hit=fst['near_contact'] if fst else None,
                landed=fst['near_landed'] if fst else None,
                powered_answer=bool(fst and fst['near_landed'] and reply),
                reply_arrival=arrival(r['events'],reply) if reply else None,
                failure_or_cap=r['tt243']['stop'],actual_last_event=r['events'][-1],actions=len(r['actions']))


def report():
    p=seal();d,setup=select()
    source={r['card']['id']:r for r in _read(STATIONARY)['rows']}
    a={r['id']:r for r in d['chosen']}
    tapes={};actions={}
    for role,bank in BANKS.items():
        f=ROOT/(role+'.json.gz')
        x=_read(f);h=_read(bank)['rows'][-1]['memory']['after']
        if (x['cards']!=setup['assessment'] or len(x['rows'])!=len(x['cards']) or
                x['plan_sha256']!=_hash(ASSESSMENT) or x['carry_sha256']!=_hash(bank) or x['cap']!=CAP or
                x['mode']!='frozen' or _hash(G.weights(f))!=x['checkpoint_sha256']):
            raise ValueError('Wrong native fixed-policy tape')
        tapes[role]={c['id']:scored(c,r,source[c['id']],h) for c,r in zip(x['cards'],x['rows'],strict=True)}
        actions[role]={c['id']:r['actions'] for c,r in zip(x['cards'],x['rows'],strict=True)}
    comparisons=[];counts={k:Counter() for k in ('all','outside',*(str(i) for i in ANCHORS))}
    for c in setup['assessment']:
        i=c['id']; meta=a[i]; roles={k:v[i] for k,v in tapes.items()}
        head=ANCHORS[meta['assigned_anchor']];other=next(k for k in ANCHORS.values() if k!=head)
        flags={k:bool(r['same'] and r['powered_answer']) for k,r in roles.items()}
        matched=all(v['same'] for v in roles.values())
        gain=matched and not roles['entry']['paid'] and flags[head]
        specific=gain and not roles[other]['paid']
        regress=[k for k in ANCHORS.values() if matched and flags['entry'] and not flags[k]]
        tag=str(meta['assigned_anchor']) if meta['status']=='near' else 'outside'
        base=actions['entry'][i]
        def fork(k):
            return next((j for j,(a,b) in enumerate(zip(base,actions[k][i]))
                         if np.asarray(a).tobytes()!=np.asarray(b).tobytes()),None)
        drow=dict(id=i,scope=tag,matched_all=matched,role=roles,physical_assignment=meta,
                  nominated_head=head,power_gain_vs_entry=gain,head_specific_gain=specific,
                  entry_pair_first_changed_tick={k:fork(k) for k in ANCHORS.values()},
                  archive_union_if_known_outcomes=any(flags.values()),regressed=regress)
        comparisons.append(drow)
        for k in (tag,'all'):
            ct=counts[k];ct['assigned']+=1;ct['fully_matched']+=matched;ct['nominated_gains']+=gain
            ct['head_specific_gains']+=specific;ct['oracle_union']+=any(flags.values())
            ct['entry_actual_matched_misses']+=matched and not roles['entry']['paid']
            for role,r in roles.items():
                ct[role+'_paid']+=bool(r['same'] and r['paid'])
                ct[role+'_powered']+=flags[role]
                ct[role+'_regressions']+=role in regress
                ct[role+'_touched_unpaid']+=bool(r['same'] and r['hit'] and not r['paid'])
                ct[role+'_untouched']+=bool(r['same'] and not r['hit'])
                ct[role+'_changed_or_missing_receipt']+=not r['same']
    _write(RESULT,dict(protocol_sha256=_hash(PLAN),releases=len(setup['assessment']),
                      invitation_counts=d['eligibility_counts'],scores=counts,rows=comparisons,
                      authorize_selector=all(counts[str(i)]['head_specific_gains']>=2 for i in ANCHORS),
                      tapes={k:_hash(ROOT/(k+'.json.gz')) for k in BANKS}))
    print(counts,flush=True)


if __name__=='__main__':
    methods=dict(seal=seal,stationary=stationary,select=select,report=report)
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=(*methods,*BANKS))
    stage=parser.parse_args().stage
    if stage in methods:
        methods[stage]()
    else:
        play(stage)
