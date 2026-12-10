"""Consolidate an actual coherent TT553 feedback policy only after paid rehearsal."""
import argparse
from pathlib import Path
from statistics import median
from unittest.mock import patch

import numpy as np

from . import (tt546_install as optics, tt553_live as initial, tt556_relative_replication as H,
               tt562_constrained_feedback as actor)
from .tt4_transfer_trial import _read, _write, _hash
from .tt19_view_full_game import digest_json
from .tt258_matched_receives import arrival
from .tt_rally_credit import rally_outcomes

ROOT=Path('artifacts/tt562_rehearsal_course')
PLAN=ROOT/'protocol.json'
S=H.S
SEED=5622013
W=('compact','lateral')
NEW={'search':8,'repeat':12,'validation':16,'final':24}
OLD={'search':4,'repeat':8,'validation':12}
ZERO='tt553'
ROLES=tuple(f'{k}{sgn}' for k in range(4) for sgn in ('+','-'))


def prior_points(exclude):
    g=_read(H.RESULT);deck=H.seal();origin=Path(deck['prior_assessment'])
    sources=[]
    regular=[(d,row['index'],H.path(d,row['index'],'learned'),d) for d in ('fresh','retention')
             for row in g[d]['rows'] if row['scores'][1] is not None and row['scores'][1]>=2]
    extra=[('pilot',i,initial.dest(i,'learned'),'pilot') for i in range(6)]
    for group,idx,f,_ in (*regular,*extra):
        z=_read(f);q=z['points'][0]
        if not z['complete'] or z['returns']<1 or (z['returns']<2 and group!='pilot'):continue
        if {pt['card']['id'] for pt in z['points']}&exclude:continue
        d=deck['decks']['fresh'] if group=='fresh' else _read(origin if group=='retention' else initial.PLAN)
        S.match.verify_stream(z,d,idx)
        sources.append(dict(id=q['card']['id'],width=q['card']['exposure'],n=z['returns'],
                           key=group,original_index=idx,source=str(f),source_sha256=_hash(f)))
    selections={k:[] for k in OLD};parity=[]
    for w in W:
        a=[q for q in sources if q['width']==w and q['n']>=2]
        # Put one prior longer example in held rehearsal if available, but do not allow
        # its uncapped value to determine the winning candidate alone.
        rank=lambda tag,q:digest_json([SEED,tag,q['id']])
        a=sorted(a,key=lambda q:rank('prior',q));positive=len(a)
        if len(a)<12:
            a.extend(sorted((q for q in sources if q['width']==w and q['n']==1),key=lambda q:rank('fallback',q)))
        if len(a)<12 or positive<11:raise ValueError(f'Insufficient disjoint paid TT553 old pool for {w}')
        a=a[:12];a=sorted(a,key=lambda q:(q['n']!=1,rank('practice',q)))
        validation=sorted(a[6:],key=lambda q:rank('validation',q))
        assert all(q['n']>=2 for q in validation)
        for k,part in [('search',a[:2]),('repeat',a[2:6]),('validation',validation)]:selections[k].extend(part)
        parity.append(min((q for q in a[:6] if q['n']>=2),key=lambda q:abs(q['n']-5)))
    return selections,parity,dict(fresh=deck['decks']['fresh'],retention=_read(origin),pilot=_read(initial.PLAN))


def fresh_decks():
    pool,raw=S.match.measured();_,_,seeds,deny,limit,_=pool.reference.candidate_pool()
    scan=S.C.NEAR.source.G
    files=set(scan.manifests(before=562))
    for d in ROOT.parent.glob('tt[45][0-9][0-9]_*'):
        if d==ROOT:continue
        for pat in ('**/*protocol.json','*plan.json','*allocation*.json','*starts.json','**/streak-*.json.gz',
                    '**/fresh-*-stock.json.gz','*enrollment.json'):
            files.update(d.glob(pat))

    def reserved(q):
        if isinstance(q,list):
            for v in q:
                if isinstance(v,(list,dict)):reserved(v)
        if isinstance(q,dict):
            for k,v in q.items():
                if k in ('continuation_ids','reserved_ids','continuation','reserve_ids') and isinstance(v,list) and len(v)<=256:
                    deny.update(i for i in v if isinstance(i,int))
                elif isinstance(v,(list,dict)):reserved(v)

    for f in sorted(files):
        q=_read(f);reserved(q)
        for v in scan.fresh.records(q):
            i=v.get('id',v.get('release'))
            if isinstance(i,int):deny.add(i)
            seeds.update(v[k] for k in ('seed','reply_seed') if isinstance(v.get(k),int))
    # TT557 uses nested already-sealed continuation decks, not top-level repeated fields.
    r=ROOT.parent/'tt557_online_course/protocol.json'
    if r.exists():deny.update(_read(r)['continuation_ids'])
    def finger(i):return digest_json({k:v for k,v in pool.rotate(raw[i]).items() if k!='id'})
    seen={finger(i) for i in deny if i in raw};ids=[]
    rng=np.random.default_rng(SEED)
    needed=sum(NEW.values())+len(NEW)*16
    for v in rng.permutation(sorted(pool.eligible(raw,deny,limit))):
        i=int(v);sig=finger(i)
        if sig in seen:continue
        seen.add(sig);ids.append(i)
        if len(ids)==needed:break
    if len(ids)!=needed:raise ValueError(f'Need {needed} unused measured releases; found {len(ids)}')

    def seed():
        while (u:=int(rng.integers(1,2**30))) in seeds:pass
        seeds.add(u);return u

    decks={};cursor=0
    for stage,n in NEW.items():
        a=ids[cursor:cursor+n];b=ids[cursor+n:cursor+n+16];cursor+=n+16
        cards=[dict(pool.card(i,'full',j,seed()),index=j,opening='random',profile='reach',exposure=W[j%2],reply_seed=seed())
               for j,i in enumerate(a)]
        decks[stage]=dict(assessment=cards,shots={str(i):pool.rotate(raw[i]) for i in a},continuation_ids=b,
                           seed=seed(),fingerprints={str(i):finger(i) for i in a+b})
    return decks,len(files)


def check():
    p=_read(PLAN)
    if any(_hash(Path(k))!=v for k,v in p['pins'].items()):raise ValueError('The enrolled motor, older evidence, camera or course changed')
    return p


def seal():
    if PLAN.exists():return check()
    prior=actor.proposal_basis(SEED+1)
    old,parity,origins=prior_points(set(prior['prior_release_ids']))
    decks,n=fresh_decks()
    paths=(Path(__file__),Path(actor.__file__),Path(H.point.__code__.co_filename),Path(H.live.__file__),
           H.PLAN,H.RESULT,initial.PLAN,H.F.TRAIN,Path(H.F.__file__),S.V.CAM_CHECKPOINT,Path(optics.__file__),
           Path(optics.ROI.__file__),Path(optics.ROI.__file__).with_name('tt546_roi_pixels.cpp'),Path(S.C.NEAR.local.partner.__file__))
    pins={str(f):_hash(f) for f in paths}
    pins.update(prior['source_paths'])
    for a in old.values():pins.update({r['source']:r['source_sha256'] for r in a})
    p=dict(schema='tt562-constrained-coherent-tt553-physical-policy-selection',seed=SEED,n_registry_files=n,
           prior=prior,new=decks,old=old,parity=parity,origins=origins,pins=pins,
           motor='Unchanged learned TT553 through first visible inbound/outbound cycle. Afterwards a single '
                 'signed coefficient matrix acts in current optical inward band with a smooth envelope. '
                 'Three attained joint coupling directions, four public current features, original physical rails. '
                 'No planner, action library, scheduled future path, per-control noise or referee input to the actor.',
           optimizer='Four antithetic motor-map directions; all eight signed whole physical policies on search. '
                 'One informed direction from earlier attained TT559/561 movements plus three orthogonal random '
                 'directions. Per sign no resampling, no backpropagation and no averaging different proper motions. '
                 'Keep at most two qualifying signs and physically repeat on a separate common practice roster. '
                 'Freeze one existing measured admissible child, or keep literal TT553. This is simulation-paired '
                 'pretraining, not a continuing deployment/single-stream update.',
           ranking='Common prospective roster. Each new width has independently capped-at-eight legal-score gain. '
                 'Within old paid compact and lateral require no poorer median, >=2 or >=5 survival, or originally '
                 'paid opening loss. Search may have one width tie but needs positive aggregate new benefit. '
                 'Rank by smaller of the two width gains, combined capped gain, paired wins, then fixed role order. '
                 'For repeat, combine both already enrolled search and repeat panels for all remaining signs. '
                 'Every uncapped result and no-feed stays in the data.',
           gate='A single child on the locked independent 16 new and 12 old validation full-streak pairs. '
                 'Require at least +1 new median, positive capped benefit separately in both widths, more new '
                 'streaks reaching 5, no original paid opening loss, and no poorer old median or >=2 or >=5 '
                 'survival in either width. Only then open previously reserved separate 24. No post-hold tuning.',
           speed='30 Hz normal exposures and actual current pixels via TT546 public history ROI, only after exact '
                 'TT553 action + public camera estimate + official and physical event parity on one archived '
                 'natural compact and one lateral full point. Full stereo if ROI fails that engineering parity.')
    ROOT.mkdir(exist_ok=True);_write(PLAN,p);return p


def params(p,role):
    return np.zeros((3,4)) if role==ZERO else ((1 if role[-1]=='+' else -1)*p['prior']['scale']*
            np.asarray(p['prior']['directions'][int(role[0])]))


def point(p,card,shot,role,j,count,roi,record=False):
    body=actor.Actor(params(p,role),p['prior']['axes'],record)
    with (optics.installed(enabled=roi) as allocated,patch.object(H.live,'Player',lambda _:body)):
        q=H.live.point(card,shot,'learned',j,count)
    q['residual']=dict(first=body.first,clocks=body.changes,peak=body.peak)
    q['roi']=bool(allocated)
    if q['roi']:q['roi_counts']=dict(allocated[0].camera.count)
    if record:q['public']=body.public
    return q


def parity(core):
    p=check();S.C.worker([core]);rr=[]
    for v in p['parity']:
        prior=_read(Path(v['source']))['points'][0]
        pair={}
        for label in ('full','roi'):
            q=point(p,prior['card'],prior['shot'],ZERO,0,0,label=='roi',True)
            f=ROOT/f"parity-{v['width']}-{label}.json.gz";_write(f,q);pair[label]=q
        fields=('actions','events','placements','counted_times','terminal')
        old={k:digest_json(pair['full'][k])==digest_json(prior[k]) for k in fields}
        if not all(old.values()):raise ValueError('Full public incumbent did not reproduce its archived original')
        exact={k:digest_json(pair['full'][k])==digest_json(pair['roi'][k]) for k in (*fields,'public')}
        rr.append(dict(id=v['id'],width=v['width'],legal=prior['closing_count'],archive=old,parity=exact,
                       clocks=len(pair['full']['actions']),cpu={k:q['point_cpu_s'] for k,q in pair.items()}))
    z=dict(protocol=_hash(PLAN),roi=all(all(q['parity'].values()) for q in rr),rows=rr)
    _write(ROOT/'parity.json',z);print('TT562 parity',z,flush=True)


def stages(p,stage):
    new=[dict(id=x['id'],width=x['exposure'],index=j,bank='new') for j,x in enumerate(p['new'][stage]['assessment'])]
    old=[dict(o,bank='old',index=j) for j,o in enumerate(p['old'].get(stage,[]))]
    return new+old


def recipe(p,stage,case):
    return (p['new'][stage],case['index']) if case['bank']=='new' else (p['origins'][case['key']],case['original_index'])


def destination(stage,x,role):return ROOT/f"{stage}-{x['bank']}-{x['index']:02}-{role}.json.gz"


def entrants(stage):
    if stage=='search':return (ZERO,*ROLES)
    stamped=_read(ROOT/'selections.json')
    if stamped['protocol']!=_hash(PLAN):raise ValueError('Stale empirical selection')
    if stage=='repeat':a=stamped['repeat']
    elif stage=='validation':a=[] if stamped.get('child') is None else [stamped['child']]
    else:a=[] if not stamped.get('final_qualified') else [stamped['child']]
    if not a:raise ValueError('No physical policy cleared the registered preceding panel')
    return (ZERO,*a)


def play(stage,core,part,parts):
    p=check();par=_read(ROOT/'parity.json');roles=entrants(stage)
    if par['protocol']!=_hash(PLAN):raise ValueError('Need qualified camera parity')
    S.C.worker([core]);source=_hash(PLAN)
    for i,x in enumerate(stages(p,stage)):
        if i%parts!=part:continue
        d,ordinal=recipe(p,stage,x);offset=i%len(roles)
        for role in (*roles[offset:],*roles[:offset]):
            f=destination(stage,x,role)
            z=_read(f) if f.exists() else dict(stage=stage,case=x,role=role,protocol=source,points=[],complete=False,returns=0)
            if z['protocol']!=source or z['case']!=x or z['role']!=role:raise ValueError('Changed exact rollout')
            if z.get('native_censored'):continue
            S.match.verify_stream(z,d,ordinal)
            while not z['complete']:
                j=len(z['points']);card,shot=S.match.serve(d,ordinal,j)
                a=point(p,card,shot,role,j,z['returns'],par['roi'])
                z['points'].append(a)
                if a['reason']=='timeout':z['native_censored']=True;_write(f,z);break
                z.update(returns=a['closing_count'],complete=a['reason']=='arm_fault')
                S.match.verify_stream(z,d,ordinal);_write(f,z)
            if x['bank']=='old' and role==ZERO and z['complete']:
                old=_read(Path(x['source']))
                if z['returns']!=old['returns'] or digest_json([q['actions'] for q in z['points']])!=digest_json([q['actions'] for q in old['points']]):
                    raise ValueError(f"Older exact TT553 baseline changed on {x['id']}")
            print('TT562',stage,x['bank'],x['id'],role,z['returns'],z['complete'],
                  sum(q['residual']['clocks'] for q in z['points']),flush=True)


def opening(stream):
    for q in stream['points']:
        u=rally_outcomes(q['events'])
        if not u:continue
        f=q['placements']['delivered'][0]
        return dict(flight=arrival(q['events'],f),paid=u[0]['legal'],powered=u[0]['powered'])
    return None


def score_pair(x,a,b):
    paid=lambda v:[r for q in v['points'] for r in rally_outcomes(q['events'])]
    z=[opening(a),opening(b)];power=[sum(r['powered'] for r in paid(v)) for v in (a,b)]
    return dict(id=x['id'],bank=x['bank'],width=x['width'],scores=[a['returns'],b['returns']],opening=z,
                complete=a['complete'] and b['complete'],cpu=[sum(q['point_cpu_s'] for q in v['points']) for v in (a,b)],
                physical=[sum(q['physical_s'] for q in v['points']) for v in (a,b)],powered=power,
                changed=sum(q['residual']['clocks'] for q in b['points']))


def compare(rows):
    def group(f):
        a=[v for v in rows if f(v)];r=[v['scores'] for v in a if v['complete']]
        gs=[dict(n=len(r),median=None if not r else median(z),total=sum(z),zeros=z.count(0),
                 ge2=sum(u>=2 for u in z),ge5=sum(u>=5 for u in z),ge10=sum(u>=10 for u in z),best=max(z,default=0))
            for z in (list([v[k] for v in r]) for k in range(2))]
        lost=sum(bool(v['opening'][0] and v['opening'][0]['paid'] and
                 (not v['opening'][1] or not v['opening'][1]['paid'])) for v in a if v['complete'])
        exact=sum(v['opening'][0] is not None and v['opening'][1] is not None and
                  v['opening'][0]['flight']==v['opening'][1]['flight'] for v in a if v['complete'])
        g=sum(min(8,y)-min(8,x) for x,y in r)
        return dict(n=len(a),stats=gs,complete=len(r)==len(a),capped_gain=g,paused_opening_loss=lost,
                    exact_openings=exact,paired_wins=sum(y>x for x,y in r),paired_losses=sum(y<x for x,y in r))
    return {k:dict(all=group(lambda q:q['bank']==k),
            by={w:group(lambda q:q['bank']==k and q['width']==w) for w in W}) for k in ('new','old')}


def admission(v,validation):
    n,o=v['new'],v['old'];a,b=n['all']['stats']
    safe=all(d['complete'] for d in (n['all'],o['all'])) and not(n['all']['paused_opening_loss'] or o['all']['paused_opening_loss'])
    for w in W:
        l,r=o['by'][w]['stats']
        safe=safe and all(l[k] is not None and r[k]>=l[k] for k in ('median','ge2','ge5'))
    gains=[n['by'][w]['capped_gain'] for w in W]
    better=min(gains)>0 and b['median']>=a['median']+1 and b['ge5']>a['ge5'] if validation else min(gains)>=0 and sum(gains)>0
    return bool(safe and better),[min(gains),sum(gains),n['all']['paired_wins']]


def read_panel(p,stage,roles):
    output={r:[] for r in roles if r!=ZERO}
    for x in stages(p,stage):
        z={r:_read(destination(stage,x,r)) for r in roles}
        if any(not(v['complete'] or v.get('native_censored')) for v in z.values()):raise ValueError('Panel has not finished')
        for r in output:output[r].append(score_pair(x,z[ZERO],z[r]))
    return output


def review(stage):
    p=check();s=ROOT/'selections.json';roles=entrants(stage)
    q=_read(s) if s.exists() else dict(protocol=_hash(PLAN))
    data=read_panel(p,stage,roles)
    pair={r:compare(rows) for r,rows in data.items()}
    source_data=data
    if stage=='repeat':
        orig=read_panel(p,'search',(ZERO,*roles[1:]))
        source_data={r:orig[r]+data[r] for r in data}
    assess={r:compare(rows) for r,rows in source_data.items()}
    best=[]
    for r,v in assess.items():
        ok,order=admission(v,stage=='validation') if stage!='final' else (False,[])
        if ok:best.append((order,-ROLES.index(r),r))
    best=sorted(best,reverse=True)
    if stage=='search':q['repeat']=[x[2] for x in best[:2]]
    if stage=='repeat':q['child']=best[0][2] if best else None
    if stage=='validation':q['final_qualified']=bool(best)
    _write(ROOT/f'{stage}-results.json',dict(protocol=_hash(PLAN),rows=data,summary=pair,
        consolidated=assess,selected=[x[2] for x in best],advance=bool(best)))
    _write(s,q)
    for r,v in pair.items():
        print('TT562',stage,r,[(b,w,[y['total'] for y in v[b]['by'][w]['stats']],
                             [y['median'] for y in v[b]['by'][w]['stats']]) for b in ('new','old') for w in W],flush=True)
    print('TT562 result',q,flush=True)


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('task',choices=('seal','parity','play','review'));a.add_argument('--stage',choices=tuple(NEW),default='search')
    a.add_argument('--core',type=int,default=3);a.add_argument('--part',type=int,default=0);a.add_argument('--parts',type=int,default=1)
    q=a.parse_args()
    if q.task=='seal':p=seal();print(_hash(PLAN),p['prior']['prior_pairs'],p['prior']['variance_top3'],flush=True)
    elif q.task=='parity':parity(q.core)
    elif q.task=='review':review(q.stage)
    else:play(q.stage,q.core,q.part,q.parts)
