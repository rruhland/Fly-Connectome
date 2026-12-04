"""Freeze and assess direct TT482 carried legal-return streaks under TT478."""
from collections import Counter
from multiprocessing import get_context
from pathlib import Path
from statistics import median
from time import process_time

import numpy as np

from . import tt482_response_course as c, tt482_response_search as s
from .tt111_course_report import paired_delta
from .tt462_streak_witness import native_stats, update_count
from .tt435_effect_report import pair
from .tt4_transfer_trial import _hash,_read,_write


PIN=c.ROOT/'transfer-protocol.json'


def admission(m):
    expected=dict(plan=_hash(c.PLAN),model=_hash(s.MODEL),transfer=_hash(Path(__file__)),official_model=m['advance'],
                  explanation='On an official own winner, play the next independently seeded preassigned normal measured serve. '
                              'No playable opening is neutral. Only a playable arm fault ends a streak. Report any unresolved exhausted streams.')
    if PIN.exists():
        if _read(PIN)!=expected:raise ValueError('Changed frozen carry policy or assessment')
    else:_write(PIN,expected)
    return _hash(PIN)


def assigned(p,index,i):
    if not i:
        deck=p['rounds']['held'];q=deck['assessment'][index]
    else:
        deck=p['rounds']['reserve'];q=deck['assessment'][(index+5*(i-1))%len(deck['assessment'])]
        rng=np.random.default_rng(c.SEED+9015+31*index+i)
        q=dict(q,seed=int(rng.integers(1,2**30)),reply_seed=int(rng.integers(1,2**30)))
    return q,deck['shots'][str(q['id'])]


def trajectory(job):
    i,role,vector=job;p=c.seal();points=[];count=0;done=False;T=process_time();C=p['rounds']['held']['assessment'][i];
    for k in range(1+len(p['rounds']['reserve']['assessment'])):
        card,shot=assigned(p,i,k);native=c.play(card,shot,vector);a=native_stats(native['events']); score=update_count(count,a)
        if a['near']!=native['own'] or a['far']!=native['far']:raise ValueError('Actual streak count differs from independent referee')
        points.append(dict(card=card,shot=shot,game=native,score=score));count=score['peak'];
        if score['next_opening'] is None:
            done=score['own_received_fault'];break
    return dict(index=i,id=C['id'],role=role,points=points,value=count,complete=done,cpu_s=process_time()-T)


def effects(row):
    M=Counter()
    for k,p in enumerate(row['points']):
        d=p['game'];a=native_stats(d['events']);score=update_count(p['score']['opening'],a)
        M.update(dict(points=1,own=a['near'],powered=a['answered'],winning=score['reason']=='opponent_miss' and a['near']>0,
                      no_opening=score['no_delivery'],arm_fault=score['own_received_fault'],
                      acted=bool(d['impulse']),controls=len(d['impulse']),delivered=a['far']))
        if score['no_delivery']:M.update(dict(legal_opening_not_answered=a['legal_serve'],initial_measured_feed_fault=not a['legal_serve']))
        if not k:M.update(dict(no_initial_playable=score['no_delivery']))
        if score!=p['score']:raise ValueError('Changed actual point-to-point scoring')
    return M


def report(a,m):
    buckets={k:[r for r in a['rows'] if r['role']==k] for k in ('base','trained')};D={};
    if len(buckets['base'])!=c.N['held'] or len(buckets['trained'])!=c.N['held']:raise ValueError('Unfinished conditional streak exam')
    for k,b in buckets.items():
        v=[r['value'] for r in b];comes=Counter()
        for r in b:comes.update(effects(r))
        good=[r['value'] for r in b if r['complete']]; D[k]=dict(scores=v,completed=len(good),incomplete=len(v)-len(good),
              own=sum(v),median=median(good) if good else None,zeros=good.count(0),five=sum(x>=5 for x in good),
              ten=sum(x>=10 for x in good),official=dict(comes),cpu_s=sum(r['cpu_s'] for r in b))
    x,y=buckets.values();e=pair([r['points'][0]['game'] for r in x],[r['points'][0]['game'] for r in y]);
    all_stats=dict(plan=_hash(c.PLAN),model=_hash(s.MODEL),physical=_hash(s.HELD),advance=True,comparison=D,first_points=e,
        score_delta=paired_delta([t['value']-r['value'] for r,t in zip(x,y,strict=True) if t['complete'] and r['complete']]))
    _write(s.REPORT,all_stats);print('TT482 physical streaks',D,all_stats['score_delta'],flush=True);return all_stats


def held(cores):
    s.seal();p=c.seal();
    if not s.MODEL.exists() or not _read(s.MODEL)['advance']:return None
    m=_read(s.MODEL);transfer_hash=admission(m);role=('base','trained');work=[(i,k) for i in range(c.N['held']) for k in role];
    f=s.HELD;a=_read(f) if f.exists() else dict(plan=_hash(c.PLAN),model=_hash(s.MODEL),transfer=transfer_hash,rows=[])
    if a['plan']!=_hash(c.PLAN) or a['model']!=_hash(s.MODEL) or a['transfer']!=transfer_hash:raise ValueError('Independent model or point assignment changed')
    have={(r['index'],r['role']):r for r in a['rows']}; pending=[(i,k,m['policy'] if k=='trained' else None) for i,k in work if (i,k) not in have]
    if pending:
        with get_context('spawn').Pool(len(cores),initializer=c.M.worker,initargs=(tuple(cores),)) as w:
            for r in w.imap_unordered(trajectory,pending,chunksize=1):
                have[(r['index'],r['role'])]=r;a['rows']=[have[k] for k in work if k in have];_write(f,a)
                print('TT482 fresh',r['id'],r['role'],r['value'],len(r['points']),r['complete'],flush=True)
    return report(a,m)
