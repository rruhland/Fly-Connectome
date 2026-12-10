"""Grade retained openings, exact legal arrivals and complete-width TT503 results."""
from argparse import ArgumentParser
from collections import Counter
from statistics import median
from . import tt542_shutter_retention as T,tt537_streak_report as S
from .tt4_transfer_trial import _hash,_read,_write
from .tt_rally_credit import rally_outcomes

def summary(rows):
    A=[r['returns'] for r in rows];C=Counter()
    for d in rows:
        for p in d['points']:
            rr=rally_outcomes(p['events'])
            C.update(points=1,actual_received=len(rr),actual_paid=sum(a['legal']for a in rr),powered=sum(a['powered']for a in rr),
                     full_legal_wins_with_far_miss=sum(a['won_on_return']for a in rr),no_feed=p['offers']==0,
                     physically_touched=sum(q['near_contact'] is not None for q in p['placements']['delivered']))
            if p['reason']=='arm_fault':C[f"arm_fault:{p['terminal']['reason']}"]+=1
    return dict(scores=A,median=float(median(A)),total=sum(A),zeros=A.count(0),best=max(A),
        at_least5=sum(x>=5 for x in A),at_least10=sum(x>=10 for x in A),**dict(C))

def compare(d,e):
    rows=[];flag=None
    first_played=[next((i for i,q in enumerate(v['points']) if q['offers']),None)for v in (d,e)]
    for j,(a,b) in enumerate(zip(d['points'],e['points'])):
        if a['card']!=b['card'] or a['shot']!=b['shot']:raise ValueError('Archive planned normal serve changed')
        t=next((i for i,(u,v) in enumerate(zip(a['actions'],b['actions']))if u!=v),None)
        window=float('inf') if t is None else t/60.+1.e-9
        if [u for u in a['events']if u['time']<=window]!=[v for v in b['events']if v['time']<=window]:
            raise ValueError('Old physical events change before first new actuation')
        pa,pb=[z['placements']['delivered']for z in (a,b)]
        A,B=[rally_outcomes(z['events'])for z in (a,b)]
        same=[]
        for i,(x,y) in enumerate(zip(pa,pb)):
            h=T.S.V.T.origin.arrival(a['events'],x);v=T.S.V.T.origin.arrival(b['events'],y)
            strict=bool(h==v and a['actions'][:x['far_contact']['step']+1]==b['actions'][:y['far_contact']['step']+1])
            receipt=dict(receipt=i+1,same_flight=h==v,same_flight_and_signed_prestrike=strict,
                pay=[u[i]['legal']for u in (A,B)],powered=[u[i]['powered']for u in (A,B)],
                touches=[u['near_contact'] is not None for u in (x,y)],
                next_legal=[u[i+1]['legal'] if len(u)>i+1 else None for u in (A,B)])
            if i==0 and first_played==[j,j]:flag=dict(receipt,point_index=j)
            if h==v:same.append(receipt)
        rows.append(dict(point=j,serve=a['card']['id'],before_actuation_equal=True,oldfirst_changed_command=t,
            actual_streak_point_return=[len(a['counted_times']),len(b['counted_times'])],identical_flight_receipts=same,
            first_both_offered=bool(pa and pb)))
    return rows,flag

def report():
    p=T.seal();U=[];V=[];rows=[];files={}
    for i,c in enumerate(p['assessment']):
        f0,f1=T.stock(i),T.output(i);b,x=map(_read,(f0,f1))
        if not x['complete'] or x['protocol_sha256']!=_hash(T.PLAN):raise ValueError('Missing actual shutter result')
        for r in (b,x):T.S.match.verify_stream(r,p,i)
        U.append(b);V.append(x);files[str(f0)]=_hash(f0);files[str(f1)]=_hash(f1)
        pairs,head=compare(b,x)
        initial=[next((q for q in r['points'] if q['offers']),None)for r in (b,x)]
        if not initial[0] or not initial[0]['counted_times']:raise ValueError('Earlier physical skill baseline did not pay')
        rows.append(dict(index=i,id=c['id'],width=c['exposure'],stock=b['returns'],shutter=x['returns'],
            first_playable_opening_paid=[bool(q and q['counted_times'])for q in initial],
            exact_original_opening=head,pairing=pairs))
    c=Counter()
    for w in rows:
        c['retained_initial_paid']+=w['first_playable_opening_paid'][1]
        if w['exact_original_opening'] and w['exact_original_opening']['same_flight']:
            c['same_original_incoming']+=1
            c['same_original_incoming_and_signed_prestrike']+=w['exact_original_opening']['same_flight_and_signed_prestrike']
            c['exact_paid_to_fault']+=not w['exact_original_opening']['pay'][1]
        c['whole_better']+=w['shutter']>w['stock']
        c['whole_worse']+=w['shutter']<w['stock']
        c['whole_tied']+=w['shutter']==w['stock']
    o=dict(protocol_sha256=_hash(T.PLAN),previously_paid_all_24=True,files=files,comparison=dict(c),rows=rows,
        stock=dict(overall=summary(U),compact=summary(U[::2]),lateral=summary(U[1::2])),
        shutter=dict(overall=summary(V),compact=summary(V[::2]),lateral=summary(V[1::2]),timing=S.timings(V)))
    _write(T.REPORT,o);print('TT542 archived retention',o['comparison'],o['stock']['overall']['median'],
                            o['shutter']['overall']['median'],flush=True);return o

if __name__=='__main__':
    q=ArgumentParser(description=__doc__);q.parse_args();report()
