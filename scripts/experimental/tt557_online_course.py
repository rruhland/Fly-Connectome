"""Chronological 96-start actual-play learning against reset and original TT503."""
import argparse
from collections import Counter
from pathlib import Path
from statistics import median
from unittest.mock import patch

import numpy as np

from . import tt557_continuing_actor as player,tt537_dense_streaks as S
from . import tt555_predictive_state as former,tt462_streak_match as match
from .tt4_transfer_trial import _read,_write,_hash
from .tt19_view_full_game import digest_json
from .tt_rally_credit import rally_outcomes

ROOT=Path('artifacts/tt557_online_course')
PLAN=ROOT/'protocol.json'
SEED=5571219
LENGTH=96
FINAL=24
RESERVE=48


def seal():
    if PLAN.exists():return check()
    ROOT.mkdir(exist_ok=True)
    prior=former.check();old=_read(former.STATS)
    if old['usable_latent']:raise ValueError('TT557 is the fixed simpler feature course')
    pool,raw=match.measured();_,_,seeds,deny,lim,_=pool.reference.candidate_pool()
    g=S.C.NEAR.source.G;files=set(g.manifests(before=557))
    for d in ROOT.parent.glob('tt[45][0-9][0-9]_*'):
        if d==ROOT:continue
        for pat in ('**/protocol.json','*starts.json','*plan.json','*allocation*.json','**/streak-*.json.gz',
                    '**/fresh-*-stock.json.gz','**/native-protocol.json'):
            files.update(d.glob(pat))
    def reserve(o):
        if not isinstance(o,dict):return
        for k in ('continuation_ids','reserve_ids','continuation_decks'):
            xx=o.get(k,[])
            if isinstance(xx,list) and len(xx)<=256:deny.update(x for x in xx if isinstance(x,int))
            if isinstance(xx,dict):
                for ys in xx.values():
                    if isinstance(ys,list) and len(ys)<=256:deny.update(x for x in ys if isinstance(x,int))
        for k in ('decks','development','fresh','practice','held'):
            if isinstance(o.get(k),dict):
                reserve(o[k])
                if k=='decks':
                    for w in o[k].values():reserve(w)
    for f in sorted(files):
        q=_read(f);reserve(q)
        for z in g.fresh.records(q):
            i=z.get('id',z.get('release'))
            if isinstance(i,int):deny.add(i)
            seeds.update(z[k] for k in ('seed','reply_seed') if isinstance(z.get(k),int))
    sig=lambda i:digest_json({k:v for k,v in pool.rotate(raw[i]).items() if k!='id'})
    rng=np.random.default_rng(SEED);seen={sig(i) for i in deny if i in raw};ids=[]
    for i in rng.permutation(sorted(v for v in pool.eligible(raw,deny,lim) if v%16!=0)):
        i=int(i);s=sig(i)
        if s in seen:continue
        seen.add(s);ids.append(i)
        if len(ids)==LENGTH+RESERVE:break
    if len(ids)!=LENGTH+RESERVE:raise ValueError('Independent measured distribution exhausted')
    def seed():
        while (s:=int(rng.integers(1,2**30))) in seeds:pass
        seeds.add(s);return s
    H=[dict(pool.card(i,'full',j,seed()),index=j,opening='random',profile='reach',
            exposure=('compact','lateral')[j%2],reply_seed=seed()) for j,i in enumerate(ids[:LENGTH])]
    # Keep the old retained physical play independent of parameter-bound anchors.
    retention=[]
    for width in ('compact','lateral'):
        items=[]
        for f in prior['sources']:
            x=_read(Path(f));q=x['points'][0];c=q['card']
            if len(x['points'])!=1 or c['exposure']!=width or q['reason']!='arm_fault' or len(q['counted_times'])<3:continue
            items.append(dict(id=c['id'],path=f,width=width))
        keep=[]
        for q in sorted(items,key=lambda v:digest_json([SEED,'retention',v['id']])):
            if q['id'] not in {c['id'] for c in keep}:keep.append(q)
            if len(keep)==6:break
        if len(keep)!=6:raise ValueError('Independent body-retention controls incomplete')
        retention.extend(keep)
    anchor=paid_anchors(prior,retention)
    # The constant actuator whitening only sets the exploration coordinates.
    # It does not predict contact or choose a reward direction.
    aux=Path('artifacts/tt545_blade_skill/effector.json')
    W=np.asarray(_read(aux)['weights'])[-5:,:].T
    gain,V=np.linalg.eigh(W.T@W+.002*np.eye(5))
    M=(V*(1./np.sqrt(gain))[None,:])@V.T
    M/=np.linalg.norm(M,ord=2)
    p=dict(schema='tt557-analytic-vector-feedback-ordinary-score-only',seed=SEED,excluded_raw_residue=0,
           assessment=H,shots={str(i):pool.rotate(raw[i]) for i in ids[:LENGTH]},
           continuation_ids=ids[LENGTH:],
           continuation_decks=dict(practice=ids[LENGTH::2],final=ids[LENGTH+1::2]),
           final_indices=list(range(LENGTH-FINAL,LENGTH)),retention=retention,
           noise_seeds=[seed() for _ in range(LENGTH)],fingerprints={str(i):sig(i) for i in ids},
           no_reward_optical_phase='Original fixed TT503 30Hz camera. Shutters/models unchanged. Current camera packet, '
                'current and previous actual encoders, current reference and previous actual issued command. The '
                'simpler post-TT555 feature choice and algorithm are fixed before any TT557 native outcome.',
           physical_decision=(
               'One bounded five-joint current direct action per physical control. Gaussian motor innovation '
               'is held for up to three moving feedback clocks and recomputed from actual states. No planned '
               'trajectory, near solver or future packet. Camera-only outward turn rearms. Random tickets match '
               'by assigned start, point, optical receive ordinal and feedback epoch, not later induced ball.'),
           learning=(
               'Point-boundary updates only, assigning labels from public own legal-award times and ordinary '
               'public terminal decisions. Unique optical window between official own awards gets legal +1. '
               'Unique final window before genuine arm-fault decision gets zero. Ambiguities or absent feeds '
               'do not teach. Current plus up to two following official outcomes, gamma .72. Legal winners '
               'get one. No native far/near contacts or bounce timestamps enter any weight update or paid '
               'anchor selection. Native placements are independent offline evidence only. Carry retains '
               'weights and covariance throughout all 96 including last 24. Reset clears before every new '
               'assigned stream but may continue between points after a win or let.'),
           inference='No new large fit, body/control replay, safety target lookup or teacher at play. '
                'Constrain the cumulative actor coefficient update on actually paid earlier anchor states; '
                'anchors never enter the stateless actuator at runtime. No hidden native phase or placement.',
           approval='First two original practice starts per live role are commissioning and count toward the '
                'same chronological 96. Resume unchanged if score attaches, normalized actions materially change '
                'and costs are feasible. Keep records and known non-feeds. No parameter or onset tuning.',
           comparison='Carry and reset genuinely execute the same 96 measured streams. Compare their last 24 with '
                'an independent original stock run on those exact starts, all terminal full legal win-carry '
                'streaks. No endpoint selection from observed scores. Archived older natural paid points remeasured '
                'at stock start and carried-frozen ending, no teacher, exploration or updates in retention.',
           anchors=anchor,whitening=M.tolist(),pins={str(f):_hash(f) for f in [Path(__file__),Path(player.__file__),
                   Path(former.__file__),former.PLAN,former.STATS,Path(S.__file__),S.PLAN,
                   S.C.servo.phase.WEIGHTS,S.V.CAM_CHECKPOINT,aux,*sorted({Path(q['path']) for q in retention})]})
    _write(PLAN,p)
    return p


def paid_anchors(prior,retention):
    retained={q['id'] for q in retention};anchor=[]
    for f in prior['sources']:
        p=_read(Path(f))
        if any(q['card']['id'] in retained for q in p['points']):continue
        local=[]
        for q in p['points']:
            frames=q['record']['public_demonstration']
            st=0
            for paid in q['counted_times']:
                end=int(paid*60.)
                rows=[a for a in frames[st:end] if a['x'] is not None and a['x'][4]<-1.1 and -1.55<a['x'][1]<-.47]
                for v in rows[::5]:
                    before=frames[max(v['t']-1,0)]
                    local.append(player.encode(v['x'],v['q'],v['ref'],before['q'],before['u']).tolist())
                st=end+1
        if len(local)>12:
            local=[local[i] for i in np.linspace(0,len(local)-1,12,dtype=int)]
        anchor.extend(local)
    if len(anchor)<300:raise ValueError('Insufficient distinct actual paid protection rows')
    return anchor


def check():
    p=_read(PLAN)
    if any(_hash(Path(k))!=v for k,v in p['pins'].items()):raise ValueError('Frozen TT557 inputs changed')
    return p


def path(role,i):return ROOT/f'{role}-{i:02d}.json.gz'


def service_deck(p,i):
    return dict(p,continuation_ids=p['continuation_decks']['final' if i in p['final_indices'] else 'practice'])


def point(p,card,shot,j,prev,state,ticket,explore,update):
    actor=player.Actor(state.W,ticket,j,p['whitening'],explore)
    with patch.object(S.C.servo.phase,'Player',lambda *a:actor):
        q=S.point('stock',card,shot,j,prev)
    public=dict(counted_times=q['counted_times'],reason=q['reason'],point_end=q['terminal']['time'])
    aligned=player.settle(public,actor.windows)
    credit=state.update(aligned,np.asarray(p['anchors'])) if update else None
    q.update(windows=actor.windows,point_boundary_update=credit)
    return S.C.servo.util.normalize(q)


def stream(p,i,role,previous):
    f=path(role,i);deck=service_deck(p,i)
    t=_read(f) if f.exists() else dict(role=role,index=i,plan=_hash(PLAN),points=[],complete=False,returns=0,
            start=previous if role=='carried' else player.State().dump(),
            current=previous if role=='carried' else player.State().dump())
    if t['plan']!=_hash(PLAN):raise ValueError('Sealed online state assignment drifted')
    if role=='carried' and t['start']!=previous:raise ValueError('Incorrect carried state from prior point series')
    match.verify_stream(t,deck,i)
    state=player.State(t['current'])
    while not t['complete']:
        j=len(t['points']);c,shot=match.serve(deck,i,j)
        one=point(p,c,shot,j,t['returns'],state,p['noise_seeds'][i],role!='stock',role!='stock')
        t['points'].append(one);t.update(complete=one['reason']=='arm_fault',returns=one['closing_count'],current=state.dump())
        match.verify_stream(t,deck,i);_write(f,t)
    print('TT557',role,i,p['assessment'][i]['id'],t['returns'],sum(q['offers'] for q in t['points']),
        sum(z['changed'] for q in t['points'] for z in q['windows']),
        (state.n,state.steps,round(np.linalg.norm(state.W),4)),flush=True)
    return t


def run(role,core,limit):
    p=check();S.C.worker([core])
    state=player.State().dump()
    indices=p['final_indices'] if role=='stock' else range(limit)
    for i in indices:
        f=path(role,i)
        if f.exists():
            t=_read(f)
            if t['complete']:
                match.verify_stream(t,service_deck(p,i),i)
                if role=='carried' and t['start']!=state:raise ValueError('Resume is not the original chronology')
                if role=='carried':state=t['current']
                continue
        t=stream(p,i,role,state)
        if role=='carried':state=t['current']


def retain(role,core):
    p=check()
    if role=='end':
        final=_read(path('carried',LENGTH-1))
        if not final['complete']:raise ValueError('Cannot qualify an unfinished endpoint')
        W=final['current']
    else:W=None
    S.C.worker([core])
    for j,c in enumerate(p['retention']):
        f=path('retention-'+role,j)
        if f.exists():continue
        old=_read(Path(c['path']))['points'][0]
        new=point(p,old['card'],old['shot'],0,0,player.State(W),SEED,False,False)
        if role=='start' and any(digest_json(new[k])!=digest_json(old[k]) for k in ('actions','events','placements')):
            raise ValueError(f'Prior proved TT503 tape did not reproduce on {c["id"]}')
        _write(f,new)
        print('TT557 retained',role,c['id'],new['closing_count'],flush=True)


def summarize(rows):
    if not rows:return None
    scores=[z['returns'] for z in rows]
    all_= [q for z in rows for q in z['points']]
    r=[w for q in all_ for w in q['windows']]
    payable=[z for q in all_ for z in rally_outcomes(q['events'])]
    return dict(n=len(rows),scores=scores,median=median(scores),total=sum(scores),zeros=scores.count(0),
        best=max(scores),at_least5=sum(v>=5 for v in scores),at_least30=sum(v>=30 for v in scores),
        at_least100=sum(v>=100 for v in scores),no_feed=sum(q['reason']=='no_playable_feed' for q in all_),
        actual_receives=len(payable),powered=sum(w['powered'] for w in payable),changed_clock=sum(w['changed'] for w in r),
        attributable_receives=sum(w['disposition']=='actual' for w in r),
        updated=sum(q['point_boundary_update']['n'] for q in all_ if q['point_boundary_update']),
        cpu_s=sum(q['point_cpu_s'] for q in all_),actual_s=sum(q['physical_s'] for q in all_))


def report():
    p=check();rows={}
    for role in ('carried','reset','stock'):
        accum={}
        for i in range(LENGTH):
            f=path(role,i)
            if f.exists():
                z=_read(f)
                if z['complete']:accum[i]=z
        rows[role]=accum
    def bins(role):
        r=rows[role]
        cuts={}
        for stride in (12,24):
            for i in range(0,LENGTH,stride):
                cur=[r[j] for j in range(i,i+stride) if j in r]
                if cur:cuts[f'{i}-{i+stride-1}']=summarize(cur)
        return cuts
    summary={k:dict(curve=bins(k),held=summarize([v for i,v in a.items() if i in p['final_indices']]),
                   final_compact=summarize([v for i,v in a.items() if i in p['final_indices']
                                           and p['assessment'][i]['exposure']=='compact']),
                   final_lateral=summarize([v for i,v in a.items() if i in p['final_indices']
                                           and p['assessment'][i]['exposure']=='lateral']))
             for k,a in rows.items()}
    old=[]
    for j,c in enumerate(p['retention']):
        item=dict(id=c['id'],width=c['width'])
        for role in ('start','end'):
            f=path('retention-'+role,j)
            if f.exists():item[role]=_read(f)['closing_count']
        old.append(item)
    _write(ROOT/'results.json',dict(protocol=_hash(PLAN),summary=summary,retention=old))
    print({k:v['held'] for k,v in summary.items()},flush=True)


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('stage',choices=('seal','play','retain','report'))
    a.add_argument('--role',default='carried')
    a.add_argument('--core',type=int,default=3)
    a.add_argument('--limit',type=int,default=LENGTH)
    opt=a.parse_args()
    if opt.stage=='seal':print(_hash(PLAN) if PLAN.exists() else [(c['id'],c['exposure']) for c in seal()['assessment']],flush=True)
    elif opt.stage=='play':run(opt.role,opt.core,opt.limit)
    elif opt.stage=='retain':retain(opt.role,opt.core)
    else:report()
