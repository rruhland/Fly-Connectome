"""Opening parity and legitimate downstream measures for the later-only learned option."""
from argparse import ArgumentParser
from collections import Counter
from math import ceil
from . import tt532_protected_selector as A,tt528_credit_report as R
from .tt4_transfer_trial import _hash,_read,_write
from .tt19_view_full_game import digest_json
from .tt_rally_credit import rally_outcomes

def opening(a,b):
    if a['card']!=b['card'] or a['shot']!=b['shot']:raise ValueError('Nonidentical point assignment')
    qa=bool(a['offers']);qb=bool(b['offers'])
    if qa!=qb:raise ValueError('Actual first arrival changed')
    if not qa:
        if any(digest_json(a[k])!=digest_json(b[k]) for k in ('events','actions','placements')):
            raise ValueError('Completed no-feed changed')
        return dict(playable=False,paid=None,controls=len(a['actions']))
    t=a['counted_times'][0] if a['counted_times'] else a['terminal']['time']
    end=ceil(t*60.-1.e-8)
    E=[e for e in a['events'] if e['time']<=t+1.e-9];F=[e for e in b['events'] if e['time']<=t+1.e-9]
    paid_a=bool(a['counted_times']);paid_b=bool(b['counted_times'])
    if paid_a!=paid_b or a['actions'][:end]!=b['actions'][:end] or E!=F:
        raise ValueError(f"Protected initial official commands/award changed on {a['card']['id']}")
    return dict(id=a['card']['id'],playable=True,paid=paid_a,until=t,controls=end,
                native_prefix_sha256=digest_json(E),command_prefix_sha256=digest_json(a['actions'][:end]))

def later_matches(a,b):
    A0=rally_outcomes(a['events']);A1=rally_outcomes(b['events']);B0=a['placements']['delivered']
    Q=[]
    for w in b['windows']:
        if not w['dose'] or not w['option_changed_controls']:continue
        leg=w['receipt']-1
        if leg>=len(B0):continue
        native=B0[leg]
        if not native['near_bounce']:continue
        upto=int(native['far_contact']['step'])+1
        h=A.S.T.origin.arrival(a['events'],native)
        if a['actions'][:upto]!=b['actions'][:upto] or h!=w['incoming']:continue
        p=A0[leg];q=A1[leg]
        m=A0[leg+1] if p['legal'] and leg+1<len(A0) else None
        n=A1[leg+1] if q['legal'] and leg+1<len(A1) else None
        Q.append(dict(id=b['card']['id'],receipt=w['receipt'],initial_incoming=h,
                current=[p['legal'],q['legal']],
                current_powered=[p['powered'],q['powered']],
                subsequent_given=[bool(m),bool(n)],
                next=[None if m is None else m['legal'],None if n is None else n['legal']],
                protected_signed_controls=w['protected_stock_controls'],physical_option_controls=w['option_changed_controls']))
    return Q

def compare(stage):
    p=A.seal();d=p['decks'][stage];B=[];P=[];rows=[];sources={}
    for i,c in enumerate(d['assessment']):
        file0=A.S.path('held','stock',i) if stage=='development' else A.outfile(stage,'stock',i)
        file1=A.outfile(stage,'protected',i)
        a,b=[_read(f)for f in (file0,file1)]
        if not a['complete'] or not b['complete']:raise ValueError('Need all actual native assigned streaks')
        for q in (a,b):A.S.MATCH.verify_stream(q,d,i)
        B.append(a);P.append(b);sources[str(file0)]=_hash(file0);sources[str(file1)]=_hash(file1)
        row=dict(index=i,id=c['id'],width=c['exposure'],stock=a['returns'],protected=b['returns'],exact_openings=[],matched_later=[],
                 protected_ordinals=[w['protected_first_eligible'] for w in b['points']])
        for x,y in zip(a['points'],b['points']):
            row['exact_openings'].append(opening(x,y));row['matched_later'].extend(later_matches(x,y))
        rows.append(row)
    ordinary,protected=R.overview(B),R.overview(P)
    native=[z for row in rows for z in row['matched_later']]
    following_plus=[z for z in native if z['current']==[True,True] and z['subsequent_given']==[True,True] and z['next']==[False,True]]
    following_minus=[z for z in native if z['current']==[True,True] and z['subsequent_given']==[True,True] and z['next']==[True,False]]
    score_delta=[r['protected']-r['stock'] for r in rows];better=sum(z>0 for z in score_delta);worse=sum(z<0 for z in score_delta)
    F0=sum(bool(q['paid']) for r in rows for q in r['exact_openings'])
    coverage=dict(exact_all_initial=len(rows),exact_common_points=sum(len(r['exact_openings']) for r in rows),
                  exact_paid_common_openings=F0,
                  before_mutual_clocks=sum(q['controls']for r in rows for q in r['exact_openings']),
                  eligible_first_ordinals=dict(Counter(str(x['receipt']) if x else 'none' for r in rows for x in r['protected_ordinals'])),
                  materially_acted_streams=sum(bool(r['material']) for r in [R.overview([p])for p in P]))
    baseline_ok=protected['material']>0 and protected['zeros']<=ordinary['zeros'] and len(rows)==len(d['assessment'])
    stronger=protected['median']>ordinary['median'] and better>=worse
    alternate=protected['median']>=ordinary['median'] and better>=worse+3 and len(following_plus)>len(following_minus)
    h=dict(protocol_sha256=_hash(A.PLAN),stage=stage,source_files=sources,rows=rows,stock=ordinary,protected=protected,
           per_width={w:dict(stock=R.overview(B[j::2]),protected=R.overview(P[j::2])) for j,w in enumerate(('compact','lateral'))},
           better=better,worse=worse,ties=score_delta.count(0),difference=score_delta,coverage=coverage,
           exact_new_current=[z for z in native if z['current']==[False,True]],
           exact_lost_current=[z for z in native if z['current']==[True,False]],
           exact_new_following=following_plus,exact_lost_following=following_minus,
           criterion=dict(baseline_protection=baseline_ok,primary=stronger,alternate=alternate),
           advance=baseline_ok and (stronger or alternate))
    if stage=='development':
        old=_read(R.RESULT);C=[]
        for w in old['learned_real_following_rescues']:
            i=next(j for j,r in enumerate(old['rows']) if w in r['common_windows']);point=w['point'];leg=w['receipt']
            item=dict(old=w,protected_receipt=None,unchanged_target_still_reached=False,doing_old_correction=False)
            if point<len(P[i]['points']):
                q=P[i]['points'][point];z=q['protected_first_eligible'];g=q['placements']['delivered']
                item['protected_receipt']=None if z is None else z['receipt']
                if len(g)>=leg and g[leg-1]['near_bounce']:
                    item['unchanged_target_still_reached']=A.S.T.origin.arrival(q['events'],g[leg-1])==w['target_incoming']
                item['doing_old_correction']=any(t['receipt']==leg and t['dose'] and t['incoming']==w['target_incoming'] for t in q['windows'])
            C.append(item)
        h['earlier_tt528_witness_availability']=C
    _write(A.DEV if stage=='development' else A.HELD,h)
    print('TT532',stage,'stock/protected medians',ordinary['median'],protected['median'],
          'W/L/T',better,worse,score_delta.count(0),'new exact following',len(following_plus),'advance',h['advance'],flush=True)
    return h

if __name__=='__main__':
    cli=ArgumentParser(description=__doc__);cli.add_argument('stage',choices=('development','fresh'));a=cli.parse_args();compare(a.stage)
