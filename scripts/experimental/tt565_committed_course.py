"""Physical acquisition and prospective test of a single public TT553/2+ choice."""
import argparse
from pathlib import Path
from statistics import median
from unittest.mock import patch

import numpy as np

from . import tt546_install as optics, tt562_rehearsal_course as original, tt565_public_choice as P
from .tt4_transfer_trial import _read, _write, _hash
from .tt19_view_full_game import digest_json
from .tt_rally_credit import rally_outcomes

ROOT=Path('artifacts/tt565_committed_course')
PLAN=ROOT/'protocol.json';MODEL=ROOT/'frozen-choice.json'
SEED=5651271
S=original.S
KNOWN=('tt553','2+')
SELECT='select'
W=original.W
N=dict(train=24,final=24)
EXACT=('actions','events','placements','counted_times','terminal')


def seal():
    if PLAN.exists():return check()
    x=original.check()
    with (patch.object(original,'SEED',SEED),patch.object(original,'NEW',N),patch.object(original,'ROOT',ROOT)):
        decks,n=original.fresh_decks()
    held=x['old']['validation']
    cf=[original.destination('validation',dict(c,bank='old',index=i),r) for i,c in enumerate(held) for r in KNOWN]
    if any(f.exists() for f in cf):raise ValueError('The separated older retention panel was opened in TT562')
    paths=[Path(__file__),Path(P.__file__),Path(original.__file__),Path(original.actor.__file__),
           original.PLAN,original.ROOT/'parity.json',original.ROOT/'search-results.json',
           original.ROOT/'search-new-04-2+.json.gz',original.ROOT/'search-new-04-tt553.json.gz',
           original.ROOT/'search-old-03-2+.json.gz',original.ROOT/'search-old-03-tt553.json.gz',
           Path(optics.__file__),Path(optics.ROI.__file__),S.V.CAM_CHECKPOINT]
    paths.extend(Path(c['source']) for c in held)
    p=dict(schema='tt565-single-public-choice-factual-physical-replication',seed=SEED,registry_count=n,
           pins={str(f):_hash(f) for f in paths},deck=decks,old=held,fields=list(P.FEATURES),
           physical='Same qualified 30 Hz public ROI, camera estimator and TT478 reply streams in every arm. '
                    'Preserve point assignment and legal-answer ledger. First independently reproduce originals '
                    'on two prior TT562 examples using the new observation/commitment wrapper.',
           signal='Commit once at the first observable clock where the two exact currently available policies '
                  'actually issue different controls. Until then their real actions are identical. Public camera '
                  'position, velocity, lateral gaps and recent actual inbound/outbound spread and direction, '
                  'plus calibrated encoder board position. No width class, release ID, score/touch trigger or '
                  'native state goes into features or decision. One choice is held through all physical points '
                  'in the streak. Restore that already active policy state, with no blend or future trajectory.',
           fit='Same 24 previously unseen actual paired complete streaks for acquisition, one common action '
               'opportunity per reachable pair, signed difference of legal totals capped separately at 8. '
               'Ties zero; neither alternate nor baseline is favored by unavailable cues or feeds. One fixed '
               'ridge regression, switch above +.20 fitted capped return, default TT553. TT562 source outcomes '
               'contribute no choice labels. Fixed-best comparison decided by acquisition capped totals only.',
           replication='To advance, at least 12 exact actionable pairs across acquisition, and in at least one '
                       'predeclared width at least three whole-streak wins and net positive capped change after '
                       'removing the strongest gain. Width is only experimental stratification, not an input. '
                       'If the alternate cannot be shown to help, stop before final examination.',
           assessment='Every final 24 from the independent reserve, online choice fixed once on live current '
                      'inputs, then frozen, against both actual experts. Reproduce its entire physical result '
                      'from the selected actual signed native branch and insist on same actions, events, '
                      'placements and referee. Run 12 independently historical paid whole TT553 controls and '
                      'selector as actual separate retention points. This is simulation-paired acquisition, '
                      'not an online weight update or a claim of new wider skill without corresponding scores.')
    ROOT.mkdir(exist_ok=True);_write(PLAN,p);return p


def check():
    p=_read(PLAN)
    if any(_hash(Path(f))!=h for f,h in p['pins'].items()):raise ValueError('Changed experts, distribution or compliance proof')
    return p


def weights():
    q=_read(MODEL)
    if q['protocol']!=_hash(PLAN) or not q['advance']:raise ValueError('Need a qualified actual alternative before opening independent play')
    return q['weights']


def point(x,card,shot,role,j,returns,prior=None,w=None):
    player=P.Committed(x,role if role in KNOWN else None,w,prior)
    with optics.installed(enabled=True) as sensors,patch.object(original.H.live,'Player',lambda _:player):
        out=original.H.live.point(card,shot,'learned',j,returns)
    out.update(commitment=player.first,selected=player.selected,roi_counts=dict(sensors[0].camera.count))
    return out


def context(p,stage,index):
    if stage in p['deck']:
        d=p['deck'][stage];return d,index,d['assessment'][index]['id']
    x=original.check();a=p['old'][index]
    return x['origins'][a['key']],a['original_index'],a['id']


def dest(stage,i,role):return ROOT/f'{stage}-{i:02d}-{role}.json.gz'


def play(stage,core,part,parts):
    p=check();x=original.check();par=_read(ROOT/'commissioning.json')
    if par['protocol']!=_hash(PLAN):raise ValueError('Run exact known-policy commissioning first')
    w=None if stage=='train' else weights()
    roles=KNOWN if stage=='train' else (P.BASE,SELECT) if stage=='old' else (*KNOWN,SELECT)
    S.C.worker([core]);finger=_hash(PLAN)
    for i in range(N.get(stage,len(p['old']))):
        if i%parts!=part:continue
        d,k,release=context(p,stage,i);order=i%len(roles)
        for role in (*roles[order:],*roles[:order]):
            f=dest(stage,i,role);fit=_hash(MODEL) if role==SELECT else None
            z=_read(f) if f.exists() else dict(stage=stage,i=i,role=role,protocol=finger,fit=fit,selected=None,points=[],complete=False,returns=0)
            if z['protocol']!=finger or z['fit']!=fit or z['role']!=role:raise ValueError('Wrong complete state')
            if z.get('native_censored'):continue
            S.match.verify_stream(z,d,k)
            while not z['complete']:
                j=len(z['points']);card,shot=S.match.serve(d,k,j)
                q=point(x,card,shot,role,j,z['returns'],z['selected'],w)
                z['points'].append(q)
                if q['reason']=='timeout':z['native_censored']=True;_write(f,z);break
                z.update(returns=q['closing_count'],complete=q['reason']=='arm_fault',selected=q['selected'])
                S.match.verify_stream(z,d,k);_write(f,z)
            if stage=='old' and role==P.BASE and z['complete']:
                old=_read(Path(p['old'][i]['source']))
                if digest_json([q['actions'] for q in z['points']])!=digest_json([q['actions'] for q in old['points']]):
                    raise ValueError('Original known TT553 retention continuation changed')
            print('TT565',stage,i,release,role,z['returns'],z['selected'],z['complete'],flush=True)


def proof():
    p=check();x=original.check();S.C.worker([3]);rows=[]
    for label,id_ in [('new-04',6706),('old-03',3056)]:
        pair=[]
        for k in KNOWN:
            f=original.ROOT/f'search-{label}-{k}.json.gz';ref=_read(f)['points'][0]
            if ref['card']['id']!=id_:raise ValueError('Wrong unchanged calibration source')
            a=point(x,ref['card'],ref['shot'],k,0,0)
            if any(digest_json(a[z])!=digest_json(ref[z]) for z in EXACT):
                raise ValueError('Wrapped expert is not its archived native policy')
            _write(ROOT/f'commission-{id_}-{k}.json.gz',a);pair.append(a)
        d=matched({'points':[pair[0]]},{'points':[pair[1]]})
        if d is None:raise ValueError('Need an executed common public decision on commissioning cases')
        rows.append(dict(id=id_,d=d,score=[int(q['closing_count']) for q in pair]))
    _write(ROOT/'commissioning.json',dict(protocol=_hash(PLAN),rows=rows))
    print('TT565 commissioning',[(r['id'],r['score'],r['d']['clock']) for r in rows],flush=True)


def matched(a,b):
    for j,(u,v) in enumerate(zip(a['points'],b['points'])):
        x,y=u['commitment'],v['commitment']
        if x is None and y is None:
            if any(digest_json(u[k])!=digest_json(v[k]) for k in EXACT):raise ValueError('Expert effect before a known public divergence')
            continue
        if x is None or y is None:raise ValueError('Decision opportunity mismatched in common prefix')
        if any(x[k]!=y[k] for k in ('clock','features','x','q','ref','base','alternate','prefix')):
            raise ValueError('Different underlying current visual/body decision')
        t=x['clock']
        if u['actions'][:t]!=v['actions'][:t] or u['actions'][t]!=x['base'] or v['actions'][t]!=y['alternate']:
            raise ValueError('Actual signed playback was not both contemporaneous counterfactuals')
        return dict(x,point=j)
    if len(a['points'])!=len(b['points']):raise ValueError('Unmatched natural streak without a commitment')
    return None


def files(p,stage,roles):
    for i in range(N.get(stage,len(p['old']))):
        d,k,id_=context(p,stage,i);g={r:_read(dest(stage,i,r)) for r in roles}
        for f in g.values():
            if not f['complete']:raise ValueError('A censored view is not a paid fault or training example')
            S.match.verify_stream(f,d,k)
        yield i,id_,d['assessment'][k]['exposure'],g


def acquire():
    p=check();rr=[]
    for i,r,w,g in files(p,'train',KNOWN):
        x,y=(g[k] for k in KNOWN);cue=matched(x,y)
        vals=[z['returns'] for z in (x,y)];d=min(vals[1],8)-min(vals[0],8)
        rr.append(dict(i=i,id=r,width=w,cue=cue,scores=vals,capped_signed=d))
    a=[q for q in rr if q['cue'] is not None]
    width={}
    for w in W:
        e=[q for q in rr if q['width']==w];v=[q['capped_signed'] for q in e]
        width[w]=dict(scores=[q['scores'] for q in e],wins=sum(q['scores'][1]>q['scores'][0] for q in e),
                      net=sum(v),net_without_largest=sum(v)-max(v),decisions=sum(q['cue'] is not None for q in e))
    useful=any(q['wins']>=3 and q['net_without_largest']>0 for q in width.values())
    passed=bool(len(a)>=12 and useful)
    q=dict(protocol=_hash(PLAN),advance=passed,decision_pairs=len(a),witness_width=width,
           fixed_best=P.WIDE if sum(q['capped_signed'] for q in rr)>0 else P.BASE,
           weights=P.fit([q['cue']['features'] for q in a],[q['capped_signed'] for q in a]).tolist() if passed else None,
           trigger=P.EXPLOIT)
    _write(MODEL,q);_write(ROOT/'acquisition.json',dict(**q,rows=rr))
    print('TT565 trained',q,flush=True)


def assess(stage):
    p=check();m=_read(MODEL);records=[]
    roles=(*KNOWN,SELECT) if stage=='final' else (P.BASE,SELECT)
    for i,r,w,g in files(p,stage,roles):
        candidate=g[SELECT];picked=candidate['selected'] or P.BASE
        same=None
        if picked in g:
            f=g[picked]
            same=all(digest_json([q[k] for q in candidate['points']])==digest_json([q[k] for q in f['points']]) for k in EXACT)
            if not same:raise ValueError('Actual selector diverged from its committed expert')
        cue=next((q['commitment'] for q in candidate['points'] if q['commitment'] is not None),None)
        if stage=='final':
            anchor=matched(g[P.BASE],g[P.WIDE])
            if (cue is None)!=(anchor is None) or (cue and any(cue[k]!=anchor[k] for k in ('clock','features','prefix'))):
                raise ValueError('Held choice did not use the actual common branch state')
        row=dict(id=r,width=w,selected=picked,eligible=cue is not None,cue=cue,exact_native_chosen=same,scores={})
        for k,v in g.items():
            z=[q for n in v['points'] for q in rally_outcomes(n['events'])]
            row['scores'][k]=dict(score=v['returns'],receives=len(z),powered=sum(q['powered'] for q in z),
                   opening_paid=z[0]['legal'] if z else None,
                   unbroken=max(len(n['counted_times']) for n in v['points']),
                   cpu=sum(q['point_cpu_s'] for q in v['points']))
        records.append(row)
    f=lambda a:dict(n=len(a),median=median(a),total=sum(a),zeros=a.count(0),ge5=sum(v>=5 for v in a),best=max(a))
    stats={role:dict(all=f([a['scores'][role]['score'] for a in records]),
               widths={w:f([a['scores'][role]['score'] for a in records if a['width']==w]) for w in W},
               power=sum(a['scores'][role]['powered'] for a in records))for role in roles}
    out=dict(protocol=_hash(PLAN),fit=_hash(MODEL),reference=m['fixed_best'],stats=stats,rows=records)
    _write(ROOT/f'{stage}-results.json',out);print('TT565',stage,stats,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('task',choices=('seal','proof','play','acquire','assess'))
    cli.add_argument('--stage',choices=('train','final','old'),default='train');cli.add_argument('--core',type=int,default=3)
    cli.add_argument('--part',type=int,default=0);cli.add_argument('--parts',type=int,default=1);a=cli.parse_args()
    if a.task=='seal':seal();print(_hash(PLAN))
    if a.task=='proof':proof()
    if a.task=='play':play(a.stage,a.core,a.part,a.parts)
    if a.task=='acquire':acquire()
    if a.task=='assess':assess(a.stage)
