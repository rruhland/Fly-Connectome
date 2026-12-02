"""Teach and withdraw a camera/encoder direct motor residual in real ordinary points."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import re
from unittest.mock import patch

import numpy as np

from . import tt307_carried_transfer as origin, tt328_continuous_feedback as ordinary
from . import tt331_direct_preparation as pupil, tt331_teacher_prefix as teacher
from .tt19_view_full_game import digest_json
from .tt258_matched_receives import arrival
from .tt4_transfer_trial import _hash, _read, _write

ROOT=Path('artifacts/tt331_direct_preparation')
PLAN=ROOT/'protocol.json'
CHECK=ROOT/'acquisition.json'
BANK=ROOT/'readout.npz'
RESULT=ROOT/'results.json'
G=origin.game
SOURCE=origin.SOURCE
RAW=origin.population
N0,NX,N_HELD,SEED=4,2,4,331021226
MIN_DOSE=.035


def st(role):
    return ROOT/(role+'.json.gz')


def historical():
    prefix=re.compile(r'^tt(\d+)(?:_|$)')
    for folder in sorted(Path('artifacts').iterdir()):
        if not folder.is_dir() or not (m:=prefix.match(folder.name)) or int(m[1])==331:
            continue
        for f in sorted(folder.rglob('*.json')):
            if ('protocol' in f.stem or f.stem.endswith('-plan') or
                f.name in ('allocation.json','next-reserve.json','design.json','plan.json')):
                yield f


def checked():
    p=_read(PLAN)
    if any(_hash(Path(f))!=h for f,h in p['pins'].items()):
        raise ValueError('Training source, teacher, direct pupil or ordinary plant changed')
    return p


def seal():
    if PLAN.exists():
        return checked()
    q=origin.seal(); h=ordinary.checked()
    control=origin.verify('frozen',q)
    selected=q['practice'][:N0+NX]
    if control['cards'][:len(selected)]!=selected or {c['id'] for c in q['practice']}&{c['id'] for c in h['assessment']}:
        raise ValueError('Training order or independent TT328 cohort changed')
    data=RAW.measured_launches(G.FEEDS)
    _,_,seeds,deny,bounds,_=RAW.reference.candidate_pool()
    hist={}
    for f in historical():
        for c in G.fresh.records(_read(f)):
            if (i:=c.get('id',c.get('release'))) in data:
                deny.add(i)
            seeds.update(c[k] for k in ('seed','reply_seed') if isinstance(c.get(k),int))
        hist[str(f)]=_hash(f)
    ids=[i for i in RAW.eligible(data,deny,bounds) if i%2]
    order=sorted(ids,key=lambda i:RAW.rotate(data[i])['pos_x'])
    rng=np.random.default_rng(SEED)
    picks=[int(rng.choice(a)) for a in np.array_split(order,N_HELD)];rng.shuffle(picks)
    def seed():
        while (x:=int(rng.integers(1,2**30))) in seeds:
            continue
        seeds.add(x)
        return x
    cards=[dict(RAW.card(i,'full',j,seed()),profile='reach',opening='random',reply_seed=seed())
           for j,i in enumerate(picks)]
    roster=dict(teach=selected[:N0],extension=selected[N0:],held=cards)
    shots={str(c['id']):q['shots'][str(c['id'])] for c in selected}|{str(i):RAW.rotate(data[i]) for i in picks}
    files=(SOURCE,G.weights(SOURCE),origin.PLAN,origin.tape('frozen'),G.weights(origin.tape('frozen')),
           ordinary.PLAN,G.FEEDS,G.COURSE.OPTIC,G.MP.BANK,Path(G.opponent.__file__),
           G.opponent.ATLAS,G.opponent.ROUTES,*G.opponent.OFFER_SOURCES,Path(pupil.__file__),
           teacher.RESULT,Path(teacher.__file__),Path(teacher.ordinary.simple.__file__),teacher.ordinary.PLAN,
           Path(ordinary.__file__),Path(teacher.speed.__file__),ordinary.origin.DAT,ordinary.partial.PLAN,
           Path(__file__))
    p=dict(schema='tt331-withdraw-tracking-direct-residual-v1',assignment=roster,shots=shots,
           ready=q['ready'],cap=G.CAP,seed=SEED,untouched_unique_recordings=len(ids),
           held_measurements={str(i):data[i] for i in picks},historical_manifests=hist,
           pins={str(f):_hash(f) for f in files},model=dict(features=pupil.FEATURES,ridge=pupil.RIDGE,
                 maximum_signed_residual=pupil.LIMIT,support=pupil.SUPPORT,clock_limit=pupil.GATE_CLOCKS),
           design='Six consecutive unfiltered TT307 source games in original order, first four scheduled, two '
                  'optional only if predeclared acquisition support has not passed. Reuse exact original frozen stock '
                  'controls. Teach via unchanged TT330 tracking lifetime and public score rearming. When a real '
                  'scored and answered receive lacked a traceable signed correction, keep it but do not invent labels. '
                  'Learn from actual bounded residual against the contemporaneous stock action on the same visited '
                  'causal camera/encoder state. Fit weighted ridge after each complete physical point. '
                  'No separate simulator, reward gradients, backprop, teacher effect, target, identity or absolute '
                  'phase in the thrown-out-teacher student. Four independent unfiltered held starts stay closed unless '
                  'the actual acquisition gate passes. All frozen roles finish ordinary points or the original cap.',
           gate=dict(minimum_presearch_paid_approaches=8,minimum_distinct_source_releases=3,
                     minimum_dose=MIN_DOSE,minimum_oof_improvement_vs_zero=.10,
                     minimum_oof_supported_fraction=.67,held_requires='Two independent new exact early-participating paid and powered '
                     'first answers relative to both stock and direction-blind, without any lost formerly powered opening.'))
    ROOT.mkdir(parents=True,exist_ok=True);_write(PLAN,p)
    print('TT331 sealed',[(k,[c['id'] for c in v]) for k,v in roster.items()],flush=True)
    return p


def episode_ledger(row, packets):
    """Reward-only observer. Earlier action features cannot see this result."""
    offers=row['placements']['delivered'];rows=[]
    o={r['leg']:r for r in offers}
    for i,a in enumerate(offers):
        start=a['far_contact']['time']
        hit=a['near_contact']
        last=hit['time'] if hit else (offers[i+1]['far_contact']['time'] if i+1<len(offers)
                                    else row['events'][-1]['time'])
        block=[q for q in packets if start<=q['tick']*pupil.DT<last]
        nonzero=lambda q:float(np.linalg.norm(q['residual']))>=MIN_DOSE
        acted=[q for q in block if nonzero(q)]
        valid=[q for q in block if q['features'] is not None]
        current=dict(leg=a['leg'],incoming=arrival(row['events'],a),touch=hit is not None,
                     paid=bool(a['near_landed']),answered=bool(a['near_landed'] and a['leg']+1 in o),
                     changed=len(acted),true_presearch_changes=sum(q['presearch'] for q in acted),
                     all_changed_ticks=[q['tick'] for q in acted],observed_packets=len(valid),
                     early_acted_labels=sum(q['presearch'] and nonzero(q) for q in valid))
        # Include actual zero corrections in an eligible rewarded trajectory.
        # Never label a failed or unanswered movement as a successful example.
        if current['answered'] and any(nonzero(q) for q in valid):
            current['credit']=dict(features=[q['features'] for q in valid],residual=[q['residual'] for q in valid],
                                   early=[q['presearch'] for q in valid],clock=[q['tick'] for q in valid])
        rows.append(current)
    return rows


def packet_intensity(groups):
    eligible={}
    for i,eps in groups.items():
        chosen=[]
        for ep in eps:
            q=np.asarray(ep['residual']); b=np.asarray(ep['early'],bool)
            indices=np.flatnonzero(b&(np.linalg.norm(q,axis=1)>=MIN_DOSE))
            if len(indices):
                chosen.append((ep,int(indices[0])))
        if chosen:eligible[i]=chosen
    return eligible


def gate(groups,p):
    chosen=packet_intensity(groups)
    details={}
    for i,ep in chosen.items():
        wr,sup,tags=pupil.fit({j:e for j,e in groups.items() if j!=i})
        errs=[]
        for e,k in ep:
            target=np.asarray(e['residual'][k]); phi=np.asarray(e['features'][k])
            passes=pupil.supported(phi,sup,tags)
            u=pupil.residual(phi,wr,sup,tags)
            prev=np.asarray(e['residual'][k-1]) if k else np.zeros(pupil.LANE)
            errs.append([np.mean((target-u)**2),np.mean(target**2),np.mean((target-prev)**2),int(passes)])
        details[i]=np.mean(errs,axis=0).tolist()
    values=np.mean(list(details.values()),axis=0) if details else np.zeros(4)
    rms=np.sqrt(values[:3])
    better=1-rms[0]/rms[1] if rms[1]>0 else 0.
    g=p['gate']; n=sum(map(len,chosen.values()))
    accepted=(n>=g['minimum_presearch_paid_approaches'] and len(chosen)>=g['minimum_distinct_source_releases']
              and better>=g['minimum_oof_improvement_vs_zero'] and rms[0]<rms[2]
              and values[3]>=g['minimum_oof_supported_fraction'])
    return dict(accepted=bool(accepted),actual_rewarded_early_approaches=n,distinct_releases=len(chosen),
                leave_release_out_rms=dict(pupil=rms[0],zero=rms[1],previous_issued_residual=rms[2]),
                relative_improvement_over_zero=better,supported_fraction=values[3],by_release=details)


def save_weights(groups, output):
    w,x,t=pupil.fit(groups)
    tmp=output.with_suffix('.tmp')
    with tmp.open('wb') as f:
        np.savez_compressed(f,weights=w,support=x,groups=t)
    tmp.replace(output)
    return _hash(output)


def teacher_docs():
    return [_read(st(k)) for k in ('teach','extension') if st(k).exists()]


def data_for(docs):
    return {c['id']:[a['credit'] for a in r['tt331']['resolved'] if 'credit' in a]
            for d in docs for c,r in zip(d['cards'],d['rows'])}


def run(role,p=None):
    if p is None:
        p=seal()
    teach=role in ('teach','extension')
    if not teach and not held_authorized(p):
        raise ValueError('No physically supported early residual, held tape remains sealed')
    deck=p['assignment'][role if teach else 'held']
    proposal=dict(parent=_hash(PLAN),assessment=deck,cap=p['cap'])
    schedule=ROOT/(('teacher-'+role) if teach else 'held') 
    plan=schedule.with_suffix('.json')
    if plan.exists() and _read(plan)!=proposal:raise ValueError('Frozen schedule changed')
    if not plan.exists():_write(plan,proposal)
    saved=st(role); known=_read(saved)['rows'] if saved.exists() else []
    index=len(known); original=G.MP.play
    groups=data_for(teacher_docs()) if teach else {}
    obs=_read(ordinary.origin.DAT) if teach else None
    envelopes=ordinary.partial.checked()['physical_envelope'] if teach else None
    learned=np.load(BANK) if role in ('student','blind') else None
    def measurements(path):
        if Path(path)!=G.FEEDS:raise ValueError('Changed assigned measured sources')
        return {c['id']:p['shots'][str(c['id'])] for c in deck}
    def instrument(*a,**kw):
        nonlocal index
        ar,stride,lo,hi,c,shot,actor=(a[i] for i in (0,3,4,5,7,8,10))
        if c!=deck[index] or shot!=p['shots'][str(c['id'])]:
            raise ValueError('Changed declared native ball or order')
        supervisor=(ordinary.EpisodeParticipant(ar,obs,envelopes,stride,lo,hi,controller=teacher.FastTracking)
                    if teach else None)
        book=pupil.PublicGate(p['ready']); offset=0; current=None; trace=[]; t=-1
        baseline,exchange=actor.step,ar.exchange
        def step(tick,eye,x,q,ref,base):
            nonlocal t,current
            t=tick
            nominal=baseline(tick,eye,x,q,ref,base)
            ref=np.asarray(ref);q=np.asarray(q)
            u=pupil.command(ref,nominal,stride,lo,hi)
            before=not actor.notes[offset:]
            flag=book.observe(t,eye,x,q,ref,u,actor.notes[offset:])
            current=dict(tick=t,state=np.asarray(x).tolist() if x is not None else None,
                         encoders=q[:5].tolist(),encoder_velocity=(book.velocity.tolist() if book.velocity is not None else None),
                         reference=ref.tolist(),stock=u.tolist(),presearch=before,
                         features=flag.tolist() if flag is not None else None)
            if supervisor is not None:
                return supervisor.action(t,eye,x,q,ref,nominal,actor.notes)
            if learned is not None and flag is not None:
                r=pupil.residual(flag,learned['weights'],learned['support'],learned['groups'],blind=role=='blind')
                current['unclipped_residual']=r.tolist()
                if np.any(r):
                    z=np.array(nominal,float,copy=True)
                    z[:5]=ref[:5]+stride[:5]*np.clip(u[:5]+r,-.8,.8)
                    return z
            return nominal
        def move(u,*v,**kw):
            nonlocal offset
            if not current or t!=current['tick']:raise ValueError('No causal pre-action observation on a physical control')
            issued=np.asarray(u)
            target=issued[:5]-np.asarray(current['stock'][:5])
            if current['state'] is not None or np.any(target):
                current.update(issued=issued.tolist(),residual=target.tolist())
                trace.append(current)
            result=exchange(u,*v,**kw)
            paid=any(e['kind']=='legal_return' and e['side']==1 for e in result[-1]['events'])
            if paid and supervisor is not None:
                supervisor.own_paid(t,actor.notes)
            # Initial measured feed can score before any causal inbound episode.
            if paid and (book.opened is not None or actor.notes[offset:]):
                book.reset(); offset=len(actor.notes)
            return result
        with patch.object(actor,'step',step),patch.object(ar,'exchange',move):
            r=original(*a,**kw)
        for q in trace:
            if np.asarray(q['issued']).tobytes()!=np.asarray(r['actions'][q['tick']]).tobytes():
                raise ValueError('Teacher target was not the real issued signed command')
        led=episode_ledger(r,trace)
        if teach:
            groups[c['id']]=[v['credit'] for v in led if 'credit' in v]
            snap=ROOT/f"readout-teach-{c['id']}.npz"
            checkpoint=save_weights(groups,snap)
        else:
            checkpoint=None
        r['tt331']=dict(trace=trace,resolved=led,teacher=supervisor.document() if supervisor else None,
                         readout_checkpoint=checkpoint,readout_groups=len(groups))
        index+=1
        print(role,c['id'],r['score']['learner'],r['score']['opponent'],sum(v['early_acted_labels'] for v in led),
              sum('credit' in v for v in led),flush=True)
        return r
    try:
        with (patch.object(G.MP,'play',instrument),patch.object(G.MP,'measured_launches',measurements),
              patch.object(G,'checked',lambda:p),ordinary.origin.fast.enabled()):
            G.evaluate(role=role,plan=plan,path=saved,source=SOURCE,draw_count=len(deck))
    finally:
        if learned is not None:learned.close()


def verify(role,p):
    d=_read(st(role));deck=p['assignment'][role if role in ('teach','extension') else 'held']
    s=_read(SOURCE)['rows'][-1]['memory']['after']
    if (d['cards']!=deck or len(d['rows'])!=len(deck) or d['cap']!=p['cap'] or
            d['carry_sha256']!=_hash(SOURCE) or d['checkpoint_sha256']!=_hash(G.weights(st(role))) or
            any(r['shot']!=p['shots'][str(c['id'])] or r['memory']!=dict(before=s,after=s)
                for r,c in zip(d['rows'],deck,strict=True))):
        raise ValueError('Physical assignment, outcome tape or stock freeze differs')
    return d


def acquisition():
    p=seal()
    a=verify('teach',p)
    b=verify('extension',p) if st('extension').exists() else None
    groups=data_for([a]+([b] if b else []))
    quality=gate(groups,p)
    learned=save_weights(groups,BANK)
    path=origin.tape('frozen')
    saved=_read(path)
    rows=[]
    for d in [a]+([b] if b else []):
        for c,r in zip(d['cards'],d['rows'],strict=True):
            q=saved['rows'][saved['cards'].index(c)]
            res=r['tt331']['resolved']
            rows.append(dict(id=c['id'],own=[q['score']['learner'],r['score']['learner']],
                     first_shared=G.same_offers(q,r),all_actual_offer_count=len(res),
                     presearch_labeled=sum(x['early_acted_labels'] for x in res),
                     credits=sum('credit' in x for x in res),
                     none_or_changed_opening=not bool(res and q['placements']['delivered'] and
                         res[0]['incoming']==arrival(q['events'],q['placements']['delivered'][0])),
                     actual_presearch_changes=sum(x['true_presearch_changes'] for x in res),
                     all_actual_teaching_commands=sum(x['changed'] for x in res)))
    result=dict(protocol_sha256=_hash(PLAN),factual_tape={role:_hash(st(role)) for role in
                    ('teach','extension') if st(role).exists()},readout_sha256=learned,
                quality=quality,rows=rows,practice_points=len(rows))
    _write(CHECK,result)
    print('TT331 acquisition',quality,flush=True)
    return result


def held_authorized(p):
    if not CHECK.exists():return False
    d=_read(CHECK)
    return (d['protocol_sha256']==_hash(PLAN) and d['readout_sha256']==_hash(BANK)
            and all(_hash(st(k))==h for k,h in d['factual_tape'].items()) and d['quality']['accepted'])


def course():
    p=seal();run('teach',p)
    d=acquisition()
    if not d['quality']['accepted']:
        run('extension',p); d=acquisition()
    if d['quality']['accepted']:
        for role in ('entry','student','blind'):
            run(role,p)
        report()


def report():
    p=checked()
    if not held_authorized(p):
        raise ValueError('No held comparison without measured acquisition')
    out={k:verify(k,p) for k in ('entry','student','blind')};rows=[]
    def first(r):
        f=r['tt331']['resolved']
        return dict(incoming=f[0]['incoming'] if f else None,paid=f[0]['paid'] if f else False,
                    powered=f[0]['answered'] if f else False,early=f[0]['true_presearch_changes'] if f else 0,
                    all=f[0]['changed'] if f else 0,touch=f[0]['touch'] if f else False)
    for i,c in enumerate(p['assignment']['held']):
        role={k:v['rows'][i] for k,v in out.items()}
        e={k:first(r) for k,r in role.items()}
        match=e['entry']['incoming'] is not None and len({x['incoming'] for x in e.values()})==1
        gain=match and e['student']['powered'] and e['student']['early']>0 and not e['entry']['paid'] and not e['blind']['paid']
        harm=match and e['entry']['powered'] and not e['student']['powered']
        rows.append(dict(id=c['id'],first=e,equal_first=match,student_specific_powered_gain=gain,
                     lost_earlier_powered=harm,own={k:r['score']['learner'] for k,r in role.items()},
                     exact_stock_student_offers=G.same_offers(role['entry'],role['student']),
                     exact_stock_blind_offers=G.same_offers(role['entry'],role['blind'])))
    qualities={}
    for k in out:
        a=[r['own'][k] for r in rows];qualities[k]=dict(total=sum(a),median=float(np.median(a)),
            thresholds={v:sum(u>=v for u in a) for v in (1,5,15,30,100)},
            timed_residuals=[sum(o['changed'] for o in r['tt331']['resolved']) for r in out[k]['rows']])
    advances=sum(r['student_specific_powered_gain'] for r in rows)>=2 and not any(r['lost_earlier_powered'] for r in rows)
    _write(RESULT,dict(protocol_sha256=_hash(PLAN),learned_sha256=_hash(BANK),
                      rows=rows,stats=qualities,advanced=advances,tape={k:_hash(st(k)) for k in out}))
    print(qualities,advances,flush=True)


if __name__=='__main__':
    modes={'seal':seal,'course':course,'acquisition':acquisition,'report':report}
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=(*modes,'teach','extension','entry','student','blind'))
    mode=parser.parse_args().stage
    if mode in modes:modes[mode]()
    else:run(mode)
