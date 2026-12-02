"""Matched official action/referee checks for the opt-in near net-clip predictor."""
from argparse import ArgumentParser
from ast import literal_eval
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import (tt351_net_near as rule, tt349_forecast_factorization as f,
               tt340_middle_low_practice as source, tt336_exact_later_repertoire as archive)
from .tt19_view_full_game import digest_json
from .tt31_curriculum import card
from .tt4_transfer_trial import _hash, _read, _write

ROOT=Path('artifacts/tt351_net_trial')
PLAN=ROOT/'protocol.json'
FACTOR=ROOT/'offline-rule-effect.json.gz'
KNOWN=ROOT/'known-results.json'
G=source.GAME
N=6
SEED=351021226


def source_before(tape,i,older):
    d,r,c=archive.archived(tape,i)
    n=d['cards'].index(c)
    loc=ROOT/f'{i}-before.json.gz'; w=G.weights(loc)
    with np.load(G.weights(older)) as a,np.load(G.weights(tape)) as b:
        floor=int(a['serial']);serial=floor+n
        tags=list(map(literal_eval,b['tags']))
        past=np.array([j for j,v in enumerate(tags) if v[0]=='live' and floor<v[1]<=serial],int)
        known=np.array([j for j,v in enumerate(tags) if v[0]=='live' and floor<v[1]],int)
        cap=len(a['tags'])
        if len(known)>=cap or len(known)!=sum(q['planner'].get('credited_fragments',0) for q in d['rows']):
            raise ValueError('Archived rows cannot reconstruct exact earlier earned history')
        fixed={k:np.concatenate((a[k],b[k][past]),axis=0)[-cap:] for k in ('tags','states','goals')}
        np.savez_compressed(w,serial=np.array(serial),**fixed)
    _write(loc,dict(cards=[],rows=[dict(memory=dict(after=r['memory']['before']))],checkpoint_sha256=_hash(w),
                    original_tape=_hash(tape),original_ancestry=_hash(older),actual_earned_before_n=n,
                    privacy_scope='Only actually earned previous awarded rows. No physical future state, action or label.'))
    return loc


def seal():
    if PLAN.exists():
        p=_read(PLAN)
        if any(_hash(Path(x))!=h for x,h in p['pins'].items()):raise ValueError('Sealed benchmark source changed')
        return p
    ROOT.mkdir(exist_ok=True,parents=True)
    prior=source.checked()
    items=((6723,1,'mixed-live','legal_net_clip'),(7847,5,'frozen','real_net_fault'),
           (3982,3,'ordinary-live','untouched'))
    pins={Path(__file__),Path(rule.__file__),rule.cont.CPP,Path(rule.cont.__file__),f.PLAN,f.FACTORS,f.PROBE,
          source.PLAN, source.SOURCE,G.weights(source.SOURCE),G.FEEDS,G.COURSE.OPTIC,
          G.opponent.ATLAS,G.opponent.ROUTES}
    real=[]
    for i,j,role,label in items:
        live=role!='frozen';tape=source.tape(role) if live else Path('artifacts/tt307_carried_transfer/frozen.json.gz')
        d,r,c=archive.archived(tape,i);o=archive.offers(r)[j]
        if not (bool(o['near_landed'])==(label=='legal_net_clip') and bool(o['near_contact'])==(label!='untouched')):
            raise ValueError('Original ordered paid/fault/miss case changed')
        before=source_before(tape,i,source.SOURCE) if live else source.SOURCE
        pins.update((tape,before,G.weights(before),G.weights(tape)))
        real.append(dict(id=i,leg=j,role=role,live=live,baseline=label,from_=str(tape),source=str(before),card=c,shot=r['shot'],
                         cap=2*j+3,exact_target=f.donor.t.arrival(r['events'],o)))
    pool=source.base.low.pool
    raw=pool.measured_launches(G.FEEDS)
    _,_,used,denied,bounds,_=pool.reference.candidate_pool()
    denied.update(prior['excluded_measurement_ids'])
    for kind in prior['layouts'].values():
        denied.update(c['id'] for c in kind['cards'])
    for k in G.manifests(before=351):
        for r in G.fresh.records(_read(k)):
            x=r.get('id',r.get('release'))
            if isinstance(x,int) and x in raw:denied.add(x)
            used.update(int(r[z]) for z in ('seed','reply_seed') if isinstance(r.get(z),int))
    rng=np.random.default_rng(SEED)
    vals=sorted(pool.eligible(raw,denied,bounds))
    chosen=list(map(int,rng.choice(vals,N,replace=False)))
    def seed():
        while (s:=int(rng.integers(1,2**30))) in used:continue
        used.add(s);return s
    held=[dict(card(i,'full',n,seed()),opening='random',profile='reach',reply_seed=seed()) for n,i in enumerate(chosen)]
    p=dict(pins={str(k):_hash(k) for k in sorted(pins)},known=real,
           prospective=dict(assessment=held,shots={str(i):pool.rotate(raw[i]) for i in chosen}),
           near_forecast_only='Physical arena, controller input camera/encoders, far law, benchmark runner and '
             'referee unmodified. A near legal rally may hit the moving net after the own strike, then still needs '
             'an actual modeled far-table bounce and positive crossing. Other objects, own-half and no-cross stay '
             'faulted. Incoming/serve programs remain unchanged. No privileged forecast is enabled in actual games.',
           deadline='Known stages branch only after prior official own score in each physical case. Verify historical '
              'replayed stock and target physical identity, preserve known paid and reject true net own-half. '
              'If at least one target actual command changed, release six presealed ordinary measurements against '
              'two matched frozen roles. No adaptation, launch selection, reranking after outcome, or edited referee.')
    _write(PLAN,p)
    print('TT351 held reserve',chosen,flush=True)
    return p


def offline():
    p=seal()
    v=_read(f.PLAN)['baseline']; raw,row,doc,_=f.donor.data(v['role'],v['id'])
    old=_read(f.FACTORS)['rows']; clocks=[d['tick'] for d in old]
    snaps,step,lim=f.snapshots(v,clocks,raw,row,doc)
    make=f.OpticalClinic
    def new(*a,**kw):
        s=make(*a,**kw);s.predict.trial=rule.kernel()[0];return s
    with patch.object(f,'OpticalClinic',new):
        updated=[f.eval_clock(k,snaps[k],raw,doc,step,lim) for k in clocks]
    checks=[]
    for q,v in zip(old,updated,strict=True):
        x=[[k,b['legal'],v['roles'][k]['legal'],b['touch'],v['roles'][k]['touch']] for k,b in q['roles'].items()]
        checks.append(dict(tick=q['tick'],old_before_after_legal_and_touch=x,details=v))
        print('TT351 rule offline',q['tick'],x,flush=True)
    _write(FACTOR,dict(protocol_sha256=_hash(PLAN),purely_offline_isolated_truth_factors=True,effect=checks))


def play(role,path,plan,source_bank,*,live=False,j=None,law=None):
    p=_read(plan); cfg='enabled'==role
    raw=G.MP.play
    def wrapped(*a,**kw):
        env,model=a[0],a[10]; step,advance=model.step,env.exchange
        active=j is None; toggle=None; ticks=0; activated=0
        def elapsed(*v,**kw):
            nonlocal ticks,active
            ret=advance(*v,**kw);ticks+=1
            if not active and any(x['kind']=='legal_return' and x['side']==1 for x in ret[-1]['events']):
                active=f.donor.t.audit(env.events,opening_side=1)['learner']>=j
            return ret
        def steer(*v,**kw):
            nonlocal toggle,activated
            if not cfg or not active:return step(*v,**kw)
            if toggle is None:toggle=rule.NearMode(model)
            activated+=1
            with toggle.enabled():
                return step(*v,**kw)
        try:
            with patch.object(model,'step',steer),patch.object(env,'exchange',elapsed):
                row=raw(*a,**kw)
        finally:
            if toggle is not None:toggle.close()
        row['tt351']=dict(toggle=cfg,active_eligible_controller_ticks=activated)
        return row
    mix=source.supply.teacher(law) if law is not None else nullcontext()
    def shots(file):
        if Path(file)!=G.FEEDS:raise ValueError('Different real measured releases')
        return {int(i):v for i,v in p['shots'].items()}
    with (mix,patch.object(G.MP,'play',wrapped),patch.object(G.MP,'measured_launches',shots),
          patch.object(G,'checked',lambda:p),patch.object(G,'CAP',p['cap']),
          patch.object(G,'FORKS',()),source.base.native.driver.enabled()):
        G.evaluate(role='tt351-'+role,plan=plan,path=path,source=source_bank,
                   draw_count=len(p['assessment']),live=live)
    return _read(path)


def same_history(a,b,frames):
    x=lambda r:[x for x in r['events'] if x['time']<=frames/60.+1.e-8]
    return a['actions'][:frames]==b['actions'][:frames] and digest_json(x(a))==digest_json(x(b))


def compare(a,b,j=None,expected=None):
    z=next((k for k,(u,v) in enumerate(zip(a['actions'],b['actions'])) if u!=v),None)
    o=archive.offers; h=f.donor.t.arrival
    own=lambda r:[r['score']['learner'],r['score']['opponent']]
    kept=[]; slates=[]
    for r in (a,b):
        if j is not None and j in o(r):
            w=o(r)[j]
            kept.append(dict(matched=h(r['events'],w)==expected,paid=w['near_landed'],touch=w['near_contact'],
                             answered=bool(w['near_landed'] and j+1 in o(r))))
            begin=w['far_contact']['time']; end=(w['near_contact'] or r['events'][-1])['time']
            slates.append([dict(tick=s['tick'],legal=s.get('legal_trials'),choice=s.get('chosen'))
                           for s in r['searches'] if begin<=s['tick']/60<=end])
        elif j is not None:
            kept.append(dict(matched=False,paid=False,missing_before_target=True,
                             genuine_feed_unanswered=bool(j-1 in o(r) and o(r)[j-1]['near_landed'])))
            slates.append([])
    until=z if z is not None else min(len(a['actions']),len(b['actions']))
    return dict(scores=[own(a),own(b)],first_actual_changed=z,exact_prefix=same_history(a,b,until),
                target=kept,slates=slates,cpu=[a['runtime_cpu_s'],b['runtime_cpu_s']],
                complete_events_equal=digest_json(a['events'])==digest_json(b['events']))


def known():
    p=seal();out=[]
    for v in p['known']:
        i=v['id']; sub=ROOT/f'{i}-plan.json'
        d=dict(assessment=[v['card']],practice=[v['card']],shots={str(i):v['shot']},cap=v['cap'],
               min_practice_starts=1,dose=10**8,parent=_hash(PLAN))
        if not sub.exists():_write(sub,d)
        elif _read(sub)!=d:raise ValueError('Changed matching controlled case')
        args=dict(plan=sub,source_bank=Path(v['source']),j=v['leg'],live=v['live'],
                  law=source.composite if v['role']=='mixed-live' else None)
        paths={r:ROOT/f'{i}-{r}.json.gz' for r in ('stock','enabled')}
        a=play('stock',paths['stock'],**args)['rows'][0]
        _,old,_=archive.archived(Path(v['from_']),i)
        if not same_history(a,old,len(a['actions'])) or a['memory']['before']!=old['memory']['before']:
            raise ValueError(f'Known stock comparison did not reproduce archived source at {i}')
        b=play('enabled',paths['enabled'],**args)['rows'][0]
        result=compare(a,b,v['leg'],v['exact_target'])
        if not result['exact_prefix']:raise ValueError('Unexpected physical move before any changed command')
        out.append(dict(id=i,label=v['baseline'],**result,tapes={k:_hash(f) for k,f in paths.items()}))
        _write(KNOWN,dict(protocol=_hash(PLAN),rows=out,complete=False))
        print('TT351 controlled',i,result['first_actual_changed'],result['scores'],flush=True)
    open_=any(r['first_actual_changed'] is not None and all(v['matched'] for v in r['target']) for r in out)
    _write(KNOWN,dict(protocol=_hash(PLAN),rows=out,complete=True,open_full_held=open_))


def held():
    p=seal(); h=_read(KNOWN)
    if not h['open_full_held'] or h['protocol']!=_hash(PLAN):raise ValueError('No real controlled movement change to test held')
    sub=ROOT/'held-plan.json';layout=dict(**p['prospective'],cap=G.CAP,parent=_hash(PLAN))
    if not sub.exists():_write(sub,layout)
    elif _read(sub)!=layout:raise ValueError('Changed fixed whole point roster')
    out={}
    for role in ('stock','enabled'):
        out[role]=play(role,ROOT/f'held-{role}.json.gz',sub,source.SOURCE)
    pairs=[dict(id=a['shot']['id'],**compare(a,b)) for a,b in zip(out['stock']['rows'],out['enabled']['rows'],strict=True)]
    delta=[r['scores'][1][0]-r['scores'][0][0] for r in pairs]
    _write(ROOT/'held-results.json',dict(protocol=_hash(PLAN),pairs=pairs,paired=G.paired_delta(delta),
                 medians=np.median([r['scores'] for r in pairs],axis=0).tolist()))


if __name__=='__main__':
    a=ArgumentParser(description=__doc__);a.add_argument('stage',choices=('seal','offline','known','held','run'));k=a.parse_args().stage
    if k=='seal':seal()
    if k in ('offline','run'):offline()
    if k in ('known','run'):known()
    if k=='held' or (k=='run' and _read(KNOWN)['open_full_held']):held()
