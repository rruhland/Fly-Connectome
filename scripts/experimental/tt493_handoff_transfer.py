"""Test a physically supported delayed controller on entirely independent complete streaks."""
from argparse import ArgumentParser
from collections import Counter
from multiprocessing import get_context
from pathlib import Path
from statistics import median
from time import process_time

import numpy as np

from . import tt493_handoff_window as t, tt493_handoff_fit as f
from .tt462_streak_witness import native_stats,update_count
from .tt435_effect_report import pair
from .tt111_course_report import paired_delta
from .tt4_transfer_trial import _hash,_read,_write


PROTOCOL=t.ROOT/'transfer-protocol.json';TAPE=t.ROOT/'held-streaks.json.gz';SCORE=t.ROOT/'held-results.json'


def assign(i,j,plan):
    if not j:
        p=plan['rounds']['held'];c=p['assessment'][i]
    else:
        p=plan['rounds']['reserve'];card=p['assessment'][(i+3*(j-1))%len(p['assessment'])];r=np.random.default_rng(t.SEED+4010+i*31+j)
        c=dict(card,index=i,seed=int(r.integers(1,2**30)),reply_seed=int(r.integers(1,2**30)))
    return c,p['shots'][str(c['id'])]


def streak(job):
    i,k,m=job;p=t.seal();clock=process_time();steps=[];score=0;done=False
    for j in range(1+len(p['rounds']['reserve']['assessment'])):
        c,s=assign(i,j,p);d=t.play(c,s,model=m);g=dict(**d['record'],id=c['id'],own=d['summary']['legal'],far=d['summary']['offers']);
        q=native_stats(g['events']);r=update_count(score,q)
        if q['near']!=g['own'] or q['far']!=g['far']:raise ValueError('Independent native referee does not match running outcome')
        steps.append(dict(card=c,shot=s,physical=g,score=r));score=r['peak']
        if r['next_opening'] is None:
            done=r['own_received_fault'];break
    return dict(index=i,id=steps[0]['card']['id'],role=k,points=steps,own=score,done=done,cpu_s=process_time()-clock)


def report(d):
    groups=[[r for r in d['rows'] if r['role']==k] for k in ('raw','learned')]
    if any(len(v)!=t.N['held'] for v in groups):raise ValueError('Incomplete frozen independent exam')
    stats={}
    for k,rows in zip(('raw','learned'),groups,strict=True):
        q=Counter();x=[]
        for r in rows:
            if r['done']:x.append(r['own'])
            for v in r['points']:
                g=v['physical'];s=v['score'];R=native_stats(g['events']);
                q.update(dict(points=1,played_no_feed=s['no_delivery'],legal_win=s['reason']=='opponent_miss',near_score=R['near'],
                              far_answers=R['answered'],offers=R['far'],actuated=bool(g['adjustment']),changed_clocks=len(g['adjustment'])))
        stats[k]=dict(scores=x,unresolved=len(rows)-len(x),own=sum(x),median=median(x) if x else None,zero=x.count(0),
                      five=sum(y>=5 for y in x),ten=sum(y>=10 for y in x),physical=dict(q))
    A,B=groups;results=pair(*[[r['points'][0]['physical'] for r in x] for x in groups]);
    dif=[b['own']-a['own'] for a,b in zip(A,B,strict=True) if a['done'] and b['done']]
    promotable=bool(dif and len(dif)==t.N['held'] and stats['learned']['median']>stats['raw']['median'] and stats['learned']['zero']<=stats['raw']['zero']
                    and sum(dif)-max(dif)>0 and not results['actual_exact'].get('initial_pay_10',0))
    z=dict(physical=_hash(TAPE),model=_hash(f.MODEL),paired=paired_delta(dif) if dif else None,roles=stats,
           exact_first=results,meets_typical_and_exact_preservation=promotable)
    _write(SCORE,z);print('TT493 frozen full evaluation',stats,z['paired'],promotable,flush=True);return z


def run(cores):
    p=t.seal();f.seal();a=_read(f.RESULT)
    if not a['final']:return None
    sig=dict(plan=_hash(t.PLAN),development=_hash(f.RESULT),model=_hash(f.MODEL),source=_hash(Path(__file__)),
             policy='Identical raw vs selective delayed direct correction. Count a legal own winner and carry across a normal preassigned serve. '
                    'Do not change the policy or use any outcome to redraw a start.')
    if not PROTOCOL.exists():_write(PROTOCOL,sig)
    if _read(PROTOCOL)!=sig:raise ValueError('Changed sealed assessment or learner')
    rows=[(i,k) for i in range(t.N['held']) for k in ('raw','learned')];q=_read(TAPE) if TAPE.exists() else dict(protocol=_hash(PROTOCOL),rows=[]);
    if q['protocol']!=_hash(PROTOCOL):raise ValueError('Changed assigned pairs')
    has={(r['index'],r['role']):r for r in q['rows']};m=_read(f.MODEL);jobs=[(i,k,m if k=='learned' else None) for i,k in rows if (i,k) not in has]
    if jobs:
        with get_context('spawn').Pool(len(cores),initializer=t.W.worker,initargs=(tuple(cores),)) as pool:
            for r in pool.imap_unordered(streak,jobs,chunksize=1):
                has[(r['index'],r['role'])]=r;q['rows']=[has[i] for i in rows if i in has];_write(TAPE,q)
                print('TT493 held',r['id'],r['role'],r['own'],r['done'],flush=True)
    return report(q)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('--cores',nargs='+',type=int,default=[2,4]);a=p.parse_args();run(a.cores)
