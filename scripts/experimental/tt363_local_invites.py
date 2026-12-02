"""Independently draw real right replies on three already earned two-score feeds."""
from argparse import ArgumentParser
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt361_exact_transfer as exact, tt341_headless_prefix as head
from .tt19_view_full_game import digest_json
from .tt286_expanded_flight_audit import timed_path
from .tt4_transfer_trial import _hash,_read,_write

ROOT=Path('artifacts/tt363_local_transfer')
PLAN=ROOT/'protocol.json'
RESULT=ROOT/'supply.json'
SOURCE=exact.h.tape('ordinary-entry')
GAME=exact.h.GAME
OP=GAME.opponent
DRIVER=exact.h.old.base.native.driver
ORIGINAL=OP.portfolio
LEG=2
ANCHOR=15745
DT=exact.h.DT
SEED=363021226
N=6
CAP=GAME.CAP
BAND=dict(x=[.275,.465],z=[.82,1.005],vy=[-4.55,-3.30],vz=[.65,2.65])
SCALES=np.array([.35,.22,.15,1.0,1.1,1.35])
WINDOW=70 # phase-controls after the confirmed earlier own award for an inactive path only


def source(i):
    d=_read(SOURCE);c,r=next((c,r) for c,r in zip(d['cards'],d['rows'],strict=True) if c['id']==i)
    return d,c,r


def request(r):
    return next((q for q in r['placements']['requested'] if q['leg']==LEG),None)


def feature(r):
    q=request(r)
    return np.r_[q['observed_ball'],q['observed_incoming']] if q else None


def seed(used,rng):
    while (i:=int(rng.integers(1,2**30))) in used:continue
    used.add(i)
    return i


def aimed(invite,c,leg,fallback=True):
    nearby=ORIGINAL(c,leg,fallback)
    if leg!=LEG:return nearby
    return [dict(t,rank=i) for i,t in enumerate([invite['new_option'],*nearby])]


def seal():
    if PLAN.exists():
        p=_read(PLAN)
        if any(_hash(Path(f))!=v for f,v in p['pins'].items()):raise ValueError('Sealed practice/checkpoint evidence changed')
        return p
    doc,anchor,ar=source(ANCHOR);t=feature(ar)
    peers=[];references={};denied=set()
    for s in GAME.manifests(before=363):
        for obj in GAME.fresh.records(_read(s)):
            denied.update(obj[k] for k in ('seed','reply_seed') if isinstance(obj.get(k),int))
    for c,r in zip(doc['cards'],doc['rows'],strict=True):
        pre=exact.h.high.later.feed_prefix(c,r,LEG)
        if pre and feature(r) is not None:
            q=request(r); distance=float(np.linalg.norm((feature(r)-t)/SCALES))
            references[c['id']]=dict(card=c,leg=LEG,cap=CAP,prev=pre,
                  source_request_s=q['time_s'],branch_tick=int(np.floor(q['time_s']/DT+1.e-8)),
                  predecessor_distance=distance,feature=feature(r).tolist())
            if c['id']!=ANCHOR:peers.append((distance,c['id']))
    others=[i for _,i in sorted(peers)[:2]]
    if len(others)!=2:raise ValueError('Two peer feeds independently earned before scheduling new target outcomes')
    rg=np.random.default_rng(SEED);invite=[]
    source_ids=(ANCHOR,ANCHOR,*others,ANCHOR,ANCHOR)
    for j,(i,edge) in enumerate(zip(source_ids,('inner','outer','outer','inner','inner','outer'),strict=True)):
        s=seed(denied,rg);r=np.random.default_rng([s,SEED,LEG]);x=(.341,.389) if edge=='inner' else (.389,.426)
        target=r.uniform([x[0],-1.44,.95,3.10],[x[1],-1.305,1.075,3.80]).tolist()
        invite.append(dict(ordinal=j+1,tag=f'offer-{j+1:02d}',source_id=i,label='root-neighbor' if i==ANCHOR else 'distinct-earned-feed',
                           right_aim_stratum=edge,seed_363=s,new_option=dict(sector='right',target=target,stratum='TT363-'+edge)))
    priors=exact.BANK;control=Path('artifacts/tt360_high_vs_ordinary/ordinary-train.json.gz')
    pins=[SOURCE,exact.PLAN,exact.ROOT/'results.json', exact.h.PLAN,Path(__file__),Path(OP.__file__),Path(DRIVER.__file__),
          OP.ROUTES,OP.ATLAS,GAME.COURSE.OPTIC,*priors.values(),*(GAME.weights(f) for f in priors.values())]
    if control.exists():pins.extend([control,GAME.weights(control)])
    p=dict(schema='tt363-prospective-right-reply-local-assay',seed=SEED,invites=invite,feeds={str(i):references[i] for i in set(source_ids)},
           pins={str(f):_hash(f) for f in pins},old_anchor=ANCHOR,peer_ranking=sorted(peers),band=BAND,
           original_target_arrival=exact.info(ar,LEG)['arrival'],anchor_receive_line=ar['placements']['delivered'][LEG]['receive_line'],
           frozen_banks={k:str(f) for k,f in priors.items()},optional_ordinary_bank=str(control),
           assignment='Four independently drawn opponent menus on one known 15745 earlier scored context. Two other '
                      'distinct old launch contexts earn two real stocks scores from the same entry prior. Those contexts '
                      'are the closest prior outgoing far-request feature vectors on the old frozen ordinary tape, '
                      'before evaluating any newly issued receive and not based on previous later near success. '
                      'A new native-far stock right aim is added at just the third request, ahead of all ordinary fallbacks. '
                      'Two fixed randomized lateral aim strata, with broad independently varying depth, rise and pace. '
                      'Sealed invite is the denominator, including unchanged, unserved, fallback or outside-band arrivals.',
           first_gate='One action-only inactive right witness for every invitation with exact original earlier commands '
                      'through the second official own score. Near then holds issued reference. Require at least four '
                      'distinct native planner-selected shaped or ordinary non-anchor band deliveries with independent '
                      'right timed witness, from at least two source contexts, to open all six active pairs. '
                      'Retain no-feed, earlier context mismatch, failed or duplicated deliveries explicitly.',
           primary='All six assigned paired full ordinary-capped points (maximum 12 points plus optional same six ordinary-only) '
                   'if supply gate passes. Same real RGB/encoder entry arm from launch until prior official own score, '
                   'then original entry stays versus frozen TT352 earned reads only. Target score of interest is a new '
                   'exact independent later ball that pays and receives a true powered reply, with losses retained. '
                   'Readonly ordinary-only comparison opens only on a useful exact new gain; record after-the-fact only, '
                   'do not allocate on outcomes. Shared 15745 context tests interpolation, not four new release claims. '
                   'Three contexts still use known launch openings, not a true fresh broad test.')
    ROOT.mkdir(parents=True,exist_ok=True);_write(PLAN,p)
    print('TT363 seals',[(a['tag'],a['source_id'],a['seed_363'],a['new_option']['target']) for a in invite],flush=True)
    return p


def fits(line):
    if not line:return False
    x,_,z=line['xyz'];_,vy,vz=line['velocity']
    return all(BAND[k][0]<=v<=BAND[k][1] for k,v in zip(('x','z','vy','vz'),(x,z,vy,vz),strict=True))


def measure(a,trace,offer):
    native=timed_path(trace,offer,a.events)
    proof=OP.old.atlas().screen(native,'right') if len(native) else None
    return dict(path=native.tolist(),right_timed_witness=proof)


def passive(invite,context,r,a):
    c=context['card'];i=context['branch_tick'];n=context['prev']['prefix_controls']
    trace=GAME.active.Trace(a);driven=[]
    with (patch.object(OP,'portfolio',lambda c,j,fallback=True:aimed(invite,c,j,fallback)),
          patch.object(a,'_contacts',trace.capture)):
        for u in range(i,n+WINDOW):
            cmd=np.asarray(r['actions'][u]) if u<n else np.zeros(a.action_size)
            _,_,done,trunc,_=a.exchange(cmd,np.zeros(5));driven.append(cmd.tolist())
            if done or trunc or (u>=n and a.rival_returns>=LEG+1 and (a._last_hitter==1 or a.ball[1]<-1.77)):
                break
    evt=a.events;all=a.point_placements();req=next((q for q in all['requested'] if q['leg']==LEG),None)
    offer=next((q for q in all['delivered'] if q['leg']==LEG),None)
    p=next((q for q in all['delivered'] if q['leg']==LEG-1),None)
    prefix=[e for e in evt if e['time']<=n*DT+1.e-9]
    prior_same=(len(driven)>=n-i and digest_json(r['actions'][:i]+driven[:n-i])==context['prev']['commands_sha256'] and
                digest_json(prefix)==context['prev']['source_native_prefix_sha256'] and
                p is not None and exact.arrival(evt,p)==context['prev']['input_before_paid'])
    witness=measure(a,trace,offer) if offer else None
    key=exact.arrival(evt,offer) if offer else None
    if req and req['portfolio']!=aimed(invite,c,LEG):raise ValueError('Physical far planner diverged from sealed independent aim')
    if offer and not (req and req['commit_time_s']<offer['far_contact']['time']):raise ValueError('Late opponent commit')
    return dict(invite=invite,exact_earlier_native_and_commands=prior_same,request=req,offer=offer,exact_arrival=key,
                observed_band=bool(offer and fits(offer['receive_line'])),proof=witness,events=evt,
                tt363_actions_from_shared=driven,physical_reports=[q for q in a.partner.reports if q['leg']==LEG])


def supply():
    head.check_worker();p=seal();rows=[];folder=ROOT/'passive';folder.mkdir(exist_ok=True)
    for i in p['feeds']:
        group=[q for q in p['invites'] if q['source_id']==int(i)];context=p['feeds'][i]
        need=[q for q in group if not (folder/(q['tag']+'.json.gz')).exists()]
        if not need:continue
        doc,c,r=source(int(i))
        with DRIVER.enabled(),exact.h.old.base.native.centered(doc['ready']),closing(OP.arena()) as a:
            a.launch(r['shot'],card=c);a.partner.reset(seed=c['seed']);front=context['branch_tick']
            for cmd in r['actions'][:front]:a.exchange(np.asarray(cmd),np.zeros(5))
            if len(a.partner.requests)!=LEG:raise ValueError('Did not branch before the targeted third far request')
            head.check_worker(a);digest=head.state(a)
            for invite in need:
                got,timing=head.serial_child(passive,invite,context,r,a)
                if head.state(a)!=digest:raise ValueError('Passive branch changed shared previous own feed')
                f=folder/(invite['tag']+'.json.gz');_write(f,dict(got,native_parent_sha256=digest,protocol_sha256=_hash(PLAN),cpu=timing))
                print('TT363 supply',invite['tag'],invite['source_id'],got['exact_earlier_native_and_commands'],
                      got['request']['selected_sector'] if got['request'] else None,got['observed_band'],
                      got['offer']['receive_line'] if got['offer'] else None,flush=True)
    previous={p['original_target_arrival']};contexts=set()
    for invite in p['invites']:
        f=folder/(invite['tag']+'.json.gz');r=_read(f)
        if r['invite']!=invite or r['protocol_sha256']!=_hash(PLAN):raise ValueError('Missed or changed passive invite')
        resp=r['exact_arrival'];novel=resp is not None and resp not in previous
        previous.add(resp)
        grade=bool(r['exact_earlier_native_and_commands'] and r['observed_band'] and novel and r['proof'] and r['proof']['right_timed_witness'])
        if grade:contexts.add(invite['source_id'])
        req=r['request']
        rows.append(dict(invite=invite,receipt=str(f),sha256=_hash(f),prefix_same=r['exact_earlier_native_and_commands'],
                         selected_new_option=bool(req and req['selected_index']==0),actual_legal_far=resp is not None,
                         novel_exact_arrival=novel,actual_witnessed_neighbor=grade,selected=req['selected_target'] if req else None,
                         actual_receive_line=r['offer']['receive_line'] if r['offer'] else None,arrival=resp))
    out=dict(protocol_sha256=_hash(PLAN),n=len(rows),rows=rows,distinct_proved_contexts=sorted(contexts),
             opens_active=bool(len(contexts)>=2 and sum(x['actual_witnessed_neighbor'] for x in rows)>=4))
    _write(RESULT,out);print('TT363 supply gate',out['opens_active'],'contexts',sorted(contexts),flush=True)
    return out


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__);cli.add_argument('stage',choices=('seal','supply'));s=cli.parse_args().stage
    {'seal':seal,'supply':supply}[s]()
