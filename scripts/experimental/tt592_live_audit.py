"""Adjudicate actual TT592 one-visit credit and independently reissue a matched stroke."""
import argparse
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt592_live_continuation as E, tt462_streak_witness as W
from .tt4_transfer_trial import _read,_hash,_write
from .tt19_view_full_game import digest_json
from .tt_rally_credit import rally_outcomes

AUDIT=E.ROOT/'physical-online-audit.json'
SIGNED=E.ROOT/'signed-public-learner-witness.json.gz'


def public_recheck(z):
    count=0
    for q in z['points']:
        v=q['settled']
        if v is None:continue
        # Official score audit only. Earlier service is not a legal learner return.
        leg=v['before_count']-q['opening_count']
        rr=rally_outcomes(q['events'])
        if not 0<=leg<len(rr):raise ValueError('Recorded action lacked an ordinary public delivery')
        mine=rr[leg]
        if mine['reward'] is None or mine['legal']!=v['legal']:
            raise ValueError('Learner consumed a mismatched official current reward')
        follow=rr[leg+1]if len(rr)>leg+1 and mine['legal']else None
        observed=None if follow is None else follow['legal']
        if observed!=v['next_legal']:
            raise ValueError('Learner attached the wrong next ordinary public reward')
        assert q['motor']['continuous']
        count+=1
    return count


def earliest_referee_prefix(z):
    out=[]
    for q in z['points']:
        if q['counted_times']:
            t=q['counted_times'][0]
            x=next(y for y in q['events']if y['kind']=='legal_return' and y['side']==1 and y['time']==t)
            out.append((q['card'],q['shot'],q['actions'][:x['step']]))
            return out
        out.append((q['card'],q['shot'],q['actions']))
    return out


def target(a):
    j,q,v=a
    leg=v['before_count']-q['opening_count']
    return E.B.A.receipts.pair_result(q,leg)


def paired(r,a,b):
    if not a or not b:return None
    j,q,u=a;n,p,v=b
    if j!=n or q['card']!=p['card']or q['shot']!=p['shot']or q['opening_count']!=p['opening_count']:
        return None
    if u['t']!=v['t']or q['actions'][:u['t']]!=p['actions'][:v['t']]or u['public']!=v['public']:
        return None
    x,y=target(a),target(b)
    if not x or not y or x['incoming']!=y['incoming']:
        return None
    return dict(role=r,case=q['card']['id'],point=j,current=[x['legal'],y['legal']],
            powered=[x['powered'],y['powered']],following=[x['next_legal'],y['next_legal']],
            receipt=x['incoming'],commands_equal_until=u['t'],same_public_state=True,
            explored=[u['choice']['explore'],v['choice']['explore']],chosen=[u['arm'],v['arm']])


def audit():
    p=E.check()
    n={};pairs=[];matched_open=0;past_open=0
    report=_read(E.REPORT)
    gainby={(q['i'],q['control']):q for q in report['matched_new_payoffs_without_exploration']}
    phase_counts={}
    for i in range(E.N):
        roles=(*E.MODES,'stock')if i>=E.N-E.LAST else E.MODES
        z={m:_read(E.output('live',i,m))for m in roles}
        assert all(earliest_referee_prefix(v)==earliest_referee_prefix(z['carry']) for v in z.values())
        matched_open+=1
        for m,u in z.items():
            n[m]=n.get(m,0)+public_recheck(u)
            observed=[q['settled']for q in u['points']if q['settled']is not None]
            phase_counts.setdefault(m,[0,0])
            phase_counts[m][0]+=len(observed)
            phase_counts[m][1]+=len(observed)>1
            if m=='carry':continue
            prior=z['carry'];q=paired(m,E.first_act(u),E.first_act(prior))
            if q is None:continue
            same_before=all(a['actions']==b['actions']and a['events']==b['events']
                            for a,b in zip(u['points'][:q['point']],prior['points'][:q['point']],strict=True))
            if not same_before:continue
            q.update(i=i,returns=[u['returns'],prior['returns']],
                     source=[str(E.output('live',i,m)),str(E.output('live',i,'carry'))],
                     attribution=gainby.get((i,m)))
            pairs.append(q)
    for i,c in enumerate(p['old']):
        stock=_read(Path(c['stocks']['tape']))
        roles=[_read(E.output('old',i,k))for k in ('carry','frozen')]
        assert all(earliest_referee_prefix(r)==earliest_referee_prefix(stock)for r in roles)
        past_open+=1
    matching_widths=[p['deck']['assessment'][i]['exposure']for i in p['final_indices']]
    rng=np.random.default_rng(592711)
    pool=np.concatenate([rng.choice(np.flatnonzero(np.asarray(matching_widths)==w),size=(20000,12))
                          for w in ('compact','lateral')],axis=1)
    score={k:np.asarray(v['returns'])for k,v in report['phases']['closing'].items()}
    paired95={}
    for k in ('reset','frozen','stock'):
        a=score['carry'][pool];b=score[k][pool]
        paired95[k]=dict(median=np.quantile(np.median(a,axis=1)-np.median(b,axis=1),[.025,.975]).tolist(),
                         mean=np.quantile(np.mean(a-b,axis=1),[.025,.975]).tolist())
    verdict=dict(protocol=_hash(E.PLAN),report=_hash(E.REPORT),learner_public_labels_verified=n,
           exact_first_award_or_fault_by_streak=matched_open,old_exact_first= past_open,
           visit_totals_and_multivisit_streaks=phase_counts,matched_current_receives=pairs,closing_paired95=paired95)
    _write(AUDIT,verdict)
    unit=[v for v in pairs if v['attribution']and v['attribution']['did_prior_experience_change']]
    print('TT592 match proof',matched_open,past_open,'labels',n,'matched',len(pairs),'actual acquired payable',[(x['i'],x['role'],x['returns'])for x in unit],flush=True)
    return verdict


def witness(core):
    os.sched_setaffinity(0,{core})
    a=audit()
    pairs=[v for v in a['matched_current_receives']if v['role']in ('reset','frozen') and
           not v['explored'][1]and v['chosen'][0]!=v['chosen'][1]]
    if not pairs:return
    decisive=max(pairs,key=lambda v:(bool(v['attribution']and v['attribution']['did_prior_experience_change']
          and v['attribution']['actual_prior_misses_needed']and v['i']>=E.N-E.LAST),
          bool(v['attribution']and v['attribution']['did_prior_experience_change']),v['i']>=E.N-E.LAST,
          abs(v['returns'][1]-v['returns'][0]), -v['i']))
    S=E.B.S;ready=_read(S.C.NEAR.source.PLAN)['ready']
    records=[]
    with (S.C.speed.fast_court(),W.court(ready)as (arena,cad),
          S.C.NEAR.local.partner.enabled([]),patch.object(S.M.C.core,'draw',E.B.A.DRAW)):
        for role,f in zip((decisive['role'],'carry'),decisive['source'],strict=True):
            z=_read(Path(f));count=0;proof=[]
            for point in z['points']:
                g=W.replay_point(arena,cad,point,role)
                count=W.validate_record(g,point,count)['closing']
                if not g['clearance']['clear']:raise ValueError('Articulated clearance failed')
                proof.append(g)
            if not z['complete']or count!=z['returns']:raise ValueError('Different signed native whole streak')
            records.append(dict(role=role,f=f,sha256=_hash(Path(f)),proof=proof,score=count))
    _write(SIGNED,dict(protocol=_hash(E.PLAN),comparative=decisive,signed=records,near_actor=False,camera=False))
    print('TT592 independent signed native',decisive['i'],decisive['case'],decisive['current'],decisive['returns'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(__doc__);p.add_argument('mode',choices=('audit','sign'));p.add_argument('--core',type=int,default=2);a=p.parse_args()
    if a.mode=='audit':audit()
    else:witness(a.core)
