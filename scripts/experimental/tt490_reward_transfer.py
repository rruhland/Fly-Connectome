"""Frozen TT490 held DeepField streaks and retained original skills."""
from argparse import ArgumentParser
from collections import Counter
from multiprocessing import get_context
from pathlib import Path
from statistics import median
from time import process_time

import numpy as np

from . import tt490_deep_reward as c, tt490_reward_fit as fit
from .tt111_course_report import paired_delta
from .tt435_effect_report import pair
from .tt462_streak_witness import native_stats,update_count
from .tt4_transfer_trial import _hash,_read,_write

R=c.ROOT/'transfer-protocol.json';OUT=c.ROOT/'results.json';KEPT=c.ROOT/'retained-points.json.gz'


def seal():
    d=fit.seal();p=_read(fit.MODEL);x=dict(source=_hash(fit.MODEL),plan=_hash(c.PLAN),transfer=_hash(Path(__file__)),
        rules='Replay frozen raw and acquired direct pose policies on all 24 independent win-carry streaks. No update. A criterion for '
              'promotion requires increased median with no added playable zero, positive total even without the largest gain, and no lost paid exact opening. '
              'Historical raw-paid controls are separate exact-retention roles and not part of model selection.')
    if R.exists():
        if _read(R)!=x:raise ValueError('Frozen independent transfer phases changed')
    else:_write(R,x)
    return _hash(R)


def point_record(physical):
    return dict(**physical['record'],id=physical['id'],own=physical['summary']['legal'],far=physical['summary']['offers'])


def assigned(index,k,p):
    if not k:
        d=p['rounds']['held']; card=d['assessment'][index]
    else:
        d=p['rounds']['reserve'];t=(index+5*(k-1))%len(d['assessment']);g=d['assessment'][t];rr=np.random.default_rng(c.SEED+9140+31*index+k)
        card=dict(g,index=index,seed=int(rr.integers(1,2**30)),reply_seed=int(rr.integers(1,2**30)))
    return card,d['shots'][str(card['id'])]


def play_streak(job):
    index,role,model=job;p=c.seal();score=0;done=False;rows=[];s=process_time()
    for j in range(len(p['rounds']['reserve']['assessment'])+1):
        card,shot=assigned(index,j,p);a=c.native(card,shot,model);g=point_record(a);native=native_stats(g['events']);r=update_count(score,native)
        if native['near']!=g['own'] or native['far']!=g['far']:raise ValueError('Actual playback credit differs from ordinary legal referee')
        rows.append(dict(card=card,shot=shot,game=g,adjudicated=r,cpu_s=a['summary']['cpu_s']));score=r['peak'];
        if r['next_opening'] is None:
            done=r['own_received_fault'];break
    return dict(index=index,id=rows[0]['card']['id'],role=role,score=score,points=rows,completed=done,cpu_s=process_time()-s)


def assess(cores):
    p=c.seal();m=_read(fit.MODEL)
    if not m['active']:
        _write(OUT,dict(advanced=False,physical_learning=_hash(fit.MODEL),reason='Fewer than two distinct new true paid receipts. Independent starts remain unopened.'))
        return None
    pin=seal();A=_read(fit.POINTS) if fit.POINTS.exists() else dict(protocol=pin,rows=[]);
    if A['protocol']!=pin:raise ValueError('Inconsistent assessment')
    roles=('raw','learned'); work=[(i,k) for i in range(c.N['held']) for k in roles];done={(x['index'],x['role']):x for x in A['rows']};
    todo=[(i,k,m if k=='learned' else None) for i,k in work if (i,k) not in done]
    if todo:
        with get_context('spawn').Pool(len(cores),initializer=c.W.worker,initargs=(tuple(cores),)) as w:
            for r in w.imap_unordered(play_streak,todo,chunksize=1):
                done[(r['index'],r['role'])]=r;A['rows']=[done[k] for k in work if k in done];_write(fit.POINTS,A)
                print('TT490 fresh',r['id'],r['role'],r['score'],len(r['points']),r['completed'],flush=True)
    d=p['protected'];jobs=[(f"{x['id']}/{k}",x,d['shots'][str(x['id'])],m if k=='learned' else None,None)
                           for x in d['assessment'] for k in roles];B=c.batch(KEPT,jobs,cores,pin)
    q={}
    for k in roles:
        L=[r for r in A['rows'] if r['role']==k];S=[r['score'] for r in L if r['completed']];T=Counter();width={};
        for r in L:
            u=width.setdefault(r['points'][0]['card']['exposure'],dict(scores=[],received=[],offers=0));u['scores'].append(r['score'])
            for h in r['points']:
                n=native_stats(h['game']['events']);p0=h['adjudicated'];D=h['game']['placements']['delivered'];
                T.update(dict(actual_points=1,qualified_offers=len(D),own_paid=n['near'],powered=n['answered'],
                              own_fault=p0['own_received_fault'],own_win=p0['reason']=='opponent_miss',
                              no_opening=p0['no_delivery'],actual_changed_ticks=len(h['game']['adjustment']),
                              intervened_points=bool(h['game']['adjustment'])))
                if p0['no_delivery']:T.update(dict(initial_serve_legal_but_unanswered=n['legal_serve'],invalid_initial_feed=not n['legal_serve']))
                u['offers']+=len(D);u['received'].extend(x['receive_line']['xyz'] for x in D if x['receive_line'] is not None)
        for u in width.values():
            x=np.asarray(u.pop('received'));u.update(median=median(u['scores']),zeros=u['scores'].count(0),total=sum(u['scores']),
                            receive_line_xz=(x.min(0)[[0,2]].tolist(),x.max(0)[[0,2]].tolist()) if len(x) else None)
        q[k]=dict(scores=S,unresolved=len(L)-len(S),own=sum(S),median=median(S) if S else None,zeros=S.count(0),
                  five=sum(x>=5 for x in S),ten=sum(x>=10 for x in S),physical=dict(T),widths=width)
    rows=[[r['points'][0]['game'] for r in A['rows'] if r['role']==role] for role in roles];first=pair(*rows);
    old=[]
    for raw,learned in zip([r for r in B['rows'] if r['key'].endswith('/raw')],[r for r in B['rows'] if r['key'].endswith('/learned')],strict=True):
        base=point_record(raw['row']);new=point_record(learned['row']);idx=raw['card']['id']; archived=_read(c.raw.ROOT/f'held-{idx}-raw.json.gz')
        if base['actions']!=archived['commands'] or base['events']!=archived['events'] or base['placements']!=archived['placements']:
            raise ValueError('Unchanged original DeepField does not reissue the historical raw control')
        old.append((base,new))
    historical=pair(*[[z[j] for z in old] for j in (0,1)]);
    X,Y=[[r for r in A['rows'] if r['role']==k] for k in roles];v=[y['score']-x['score'] for x,y in zip(X,Y,strict=True) if x['completed'] and y['completed']];
    lost=first['actual_exact'].get('initial_pay_10',0);hist_lost=historical['actual_exact'].get('initial_pay_10',0)
    promoted=not any(q[k]['unresolved'] for k in roles) and q['learned']['median']>q['raw']['median'] and q['learned']['zeros']<=q['raw']['zeros'] and sum(v)-max(v)>0 and not(lost or hist_lost)
    report=dict(advanced=True,promoted=promoted,protocol=pin,held=_hash(fit.POINTS),kept=_hash(KEPT),roles=q,paired=paired_delta(v),
                first_points=first,old_retention=historical,excluded_largest_gain=sum(v)-max(v))
    _write(OUT,report);print('TT490 full',q,'exact',first['actual_exact'],'existing controls',historical['actual_exact'],'promoted',promoted,flush=True);return report


if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('--cores',nargs='+',type=int,default=[2,4]);a=p.parse_args();assess(a.cores)
