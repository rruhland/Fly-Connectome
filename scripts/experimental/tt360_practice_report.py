"""Assess original and independently sealed ordinary rooms for TT360 without replaying any archive."""
from collections import Counter
from pathlib import Path

import numpy as np

from . import tt360_high_vs_ordinary as c
from .tt4_transfer_trial import _hash, _read, _write

h=c.h
rr=c.rr


def source(role):
    if role.startswith('original:'):
        key=role.removeprefix('original:');f=c.ORIGINAL[key]; d=h.finished(f,c.OLD_N)
        return f,d
    if role=='practice-high':return c.HIGH,h.finished(c.HIGH,c.OLD_N)
    return c.tape(role),c.verify_role(role)


def group(names,scope):
    out={}; raw={}
    for k,alias in names.items():
        f,data=source(alias); rows=[]
        for card,row in zip(data['cards'],data['rows'],strict=True):
            inactive=_read(rr.reference(card['id'])) if scope=='reused_later' else None
            rows.append(rr.report_row(card,row,inactive))
        raw[k]=data
        s=rr.many(rows);s['scored_tape']=str(f);s['scored_tape_sha256']=_hash(f)
        s['score_vector']=[r['actual_score'][0] for r in rows];s['cpu_s']=sum(r['cpu_s'] for r in rows)
        out[k]=s
    if any(d['cards']!=next(iter(raw.values()))['cards'] for d in raw.values()):raise ValueError('Comparison used unmatched complete starts')
    return out,raw


def exact_modes(a,b,leg):
    t=rr.pair(a,b,leg); items=t['rows']; score=np.asarray([x['physical_scores'] for x in items]); step=score[:,1,0]-score[:,0,0]
    drop=np.argmax(np.abs(step)); t['exclude_biggest_abs_difference']=dict(id=items[drop]['id'],removed=int(step[drop]),
             remaining_delta=int(sum(step)-step[drop]),paired_median_a_b=[float(np.median(x)) for x in np.delete(score[:,:,0],drop,axis=0).T])
    return t


def practice_ledger(a,b):
    # The delivered outcomes were produced by physically different learned environments by design.
    # This is a dose/exposure comparison, not a skill test against the same actual rival policy.
    cases=[]
    for u,v in zip(a['rows'],b['rows'],strict=True):
        assert u['id']==v['id']; x,y=u['offers'],v['offers']; seen=bool(x and y)
        same=bool(seen and x[0]['physical_incoming']==y[0]['physical_incoming'])
        cases.append(dict(id=u['id'],actual_opening_receipt_exact=same,both_missed_delivery=not x and not y,
            first_paid=[x[0]['grade']=='paid' if x else None,y[0]['grade']=='paid' if y else None],
            distinct_after_opening_reason='Both arms have their own native received states and their rule selects before far impact.'))
    return dict(cases=cases,exact_physical_openings=sum(q['actual_opening_receipt_exact'] for q in cases),
                paired_start_includes_jointly_missing=sum(q['both_missed_delivery'] for q in cases))


def report():
    p=c.seal(); out={}; names={
        'practice':{'ordinary':'ordinary-train','high':'practice-high'},
        'reused_ordinary':{'entry':'original:ordinary-held-entry','ordinary':'reuse-ordinary-trained','high':'original:ordinary-held-high'},
        'reused_later':{'entry':'original:later-held-entry','ordinary':'reuse-later-trained','high':'original:later-held-high'},
        'fresh_ordinary':{'entry':'fresh-entry','ordinary':'fresh-ordinary-trained','high':'fresh-high-trained'}}
    for scope,roles in names.items():
        d,raw=group(roles,scope)
        if scope=='practice':
            pair=practice_ledger(d['ordinary'],d['high'])
        else:
            leg=int(scope=='reused_later')
            pair={a+'__'+b:exact_modes(d[a],d[b],leg) for a,b in (('entry','ordinary'),('entry','high'),('ordinary','high'))}
            if leg:
                rs={k:v['rows'] for k,v in raw.items()}; data=[]
                for a,o,b in zip(rs['entry'],rs['ordinary'],rs['high'],strict=True):
                    end=a['tt352']['first_own_score_control']; n=end if end else len(a['actions'])
                    same=all(a['actions'][:n]==r['actions'][:n] and r['tt352']['first_own_score_control']==end for r in (o,b))
                    data.append(dict(id=a['shot']['id'],physically_identical_earned_prefix=same,after_control=end))
                pair['common_entrance_before_actual_reward']=data
        out[scope]=dict(roles=d,paired=pair)
    independently_tested=out['fresh_ordinary']['roles']; tied=out['fresh_ordinary']['paired']['ordinary__high']
    best_ordinary=independently_tested['ordinary']; best_high=independently_tested['high']; entrance=independently_tested['entry']
    decision=dict(high_minus_ordinary_independent=dict(total=tied['paired_own_score']['sum'],
        median=best_high['median']-best_ordinary['median'],threshold_ge5=best_high['above']['5']-best_ordinary['above']['5'],
        excluding_max_pair_difference=tied['exclude_biggest_abs_difference']['remaining_delta']),
        high_beats_ordinary_on_independent_total_and_median=best_high['median']>best_ordinary['median'] and
                best_high['totals'][0]>best_ordinary['totals'][0],
        high_beats_entrance_on_independent_total_and_median=best_high['median']>entrance['median'] and
                best_high['totals'][0]>entrance['totals'][0])
    f=c.ROOT/'results.json';_write(f,dict(protocol_sha256=_hash(c.PLAN),scopes=out,decision=decision,
          evidence_source_sha256=_hash(Path(__file__)),reuse_no_rerender=True,degree_equal_starts_not_paid_fragments=True))
    for k,q in out.items():
        print(k,{j:[r['totals'],r['median'],r['above']['5']] for j,r in q['roles'].items()},flush=True)
    print(decision,flush=True)


if __name__=='__main__':report()
