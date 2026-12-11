"""Read-only checks of TT591 original openings and deterministic future requests."""
from argparse import ArgumentParser
from pathlib import Path
from statistics import median
from time import process_time,perf_counter

import numpy as np

from . import tt583_incoming_audit as P
from .tt_rally_credit import rally_outcomes

ROOT=Path('artifacts/tt591_old_futures')


def run(require_complete=False):
    cpu,wall=process_time(),perf_counter();p=P.read(ROOT/'protocol.json');errors=[];rows=[];pending=[]
    for f,h in p['pins'].items():
        if P.filehash(f)!=h:errors.append(dict(where=f,reason='sealed source changed'))
    for parent in p['parents']:
        i=parent['index'];first=parent['first_playable_point']
        old={r:P.read(v['file'])for r,v in parent['sources'].items()}
        for j,future in enumerate(parent['futures']):
            tapes={}
            for role in p['roles']:
                path=ROOT/f'old-{i:02d}-future-{j:02d}-{role}.json.gz'
                if not path.exists():pending.append(str(path));continue
                z=P.read(path);tapes[role]=z
                if len(z['points'])<=first or 'opening_audit'not in z:
                    pending.append(str(path));continue
                row=dict(index=i,id=parent['id'],alternate=j,role=role,source=str(path),source_sha256=P.filehash(path),
                    score=z['returns'],complete=z['complete'],censored=z.get('censored',False))
                if not z['complete']:pending.append(str(path))
                checks=dict(protocol=z['protocol']==P.filehash(ROOT/'protocol.json'),
                    first_incoming=P.incoming(z['points'][first],0)==P.incoming(old[role]['points'][first],0),
                    original_no_feed_points=all(all(P.digest(q[k])==P.digest(old[role]['points'][n][k])
                        for k in ('card','shot','actions','events','placements'))for n,q in enumerate(z['points'][:first])),
                    all_opening_checks=all(z['opening_audit']['checks'].values()))
                observed=0;request_examples=[]
                for n,q in enumerate(z['points']):
                    card=q['card']
                    seed=int(np.random.default_rng([future['seed'],n,59137]).integers(1,2**30))
                    for request in q['placements']['requested']:
                        leg=request['leg'];use=card if n<first or not leg else dict(card,reply_seed=seed)
                        rng=np.random.default_rng([int(use['seed']),399061871]if not leg else[int(use['reply_seed']),399061871,leg])
                        # Independently reproduce the original TT399 continuous
                        # sample and TT439/409 lateral transformation.
                        bounds=[[-.13,.13],[-1.32,-1.255],[1.035,1.096],[3.30,3.87]]
                        lo,hi=np.asarray(bounds).T
                        target=rng.uniform(lo,hi).tolist()
                        if card['exposure']=='compact':target[0]*=.18/.13
                        else:
                            lr=np.random.default_rng([use['reply_seed']if leg else use['seed'],409120226,leg])
                            target[0]=lr.uniform(0.,.33)*(-1 if lr.random()<.5 else 1)
                        ok=target==request['target']
                        checks['all_requests_exact']=checks.get('all_requests_exact',True)and ok
                        if leg==1:request_examples.append(dict(point=n,time_s=request['time_s'],target=request['target']))
                        observed+=1
                row.update(checks=checks,actual_requests=observed,next_request_examples=request_examples)
                lifetime=z['points'][first];future_offers=rally_outcomes(lifetime['events'])[1:]
                row['first_playable_point']=dict(reason=lifetime['reason'],paid=len(lifetime['counted_times']),
                    following_offers=len(future_offers),following_paid=sum(r['legal']for r in future_offers),
                    following_answered=sum(r['powered']for r in future_offers),
                    first_next_paid=None if not future_offers else future_offers[0]['legal'])
                # Stock's completed TT585 source includes actual public optical/body
                # rows. Compare only the common physically fixed opening prefix.
                if role=='stock':
                    new=z['points'][first];source=old[role]['points'][first]
                    near=P.delivered(source,0)['near_contact'];sep=P.separation(source,near,'learner_racket')
                    stop=int(np.ceil((sep or near)['time']*60.-1e-7))
                    row['stock_actual_public_prefix']=all(all(a[k]==b[k]for k in ('t','x','q','ref'))
                        and a['u']==b['issued']for a,b in zip(new['public_control'][:stop],source['public_control'][:stop],strict=True))
                    checks['stock_actual_public_prefix']=row['stock_actual_public_prefix']
                for key,ok in checks.items():
                    if not ok:errors.append(dict(where=str(path),reason=key))
                rows.append(row)
            if len(tapes)==2:
                # Shared target lottery, never a claim of identical physical replies.
                for n in range(min(len(z['points'])for z in tapes.values())):
                    a,b=(z['points'][n]for z in tapes.values())
                    ar={r['leg']:r['target']for r in a['placements']['requested']}
                    br={r['leg']:r['target']for r in b['placements']['requested']}
                    if any(ar[k]!=br[k]for k in ar.keys()&br.keys()):errors.append(dict(where=[i,j,n],reason='paired common request differs'))
    summary={}
    for role in p['roles']:
        rr=[r for r in rows if r['role']==role and r['complete']];v=[r['score']for r in rr]
        original=[c['original'][role]for c in p['parents']]
        summary[role]=dict(n=len(v),total=sum(v),median=median(v)if v else None,zeros=v.count(0),
            original12=dict(total=sum(original),median=median(original),scores=original),
            original_score_repeated=sum(r['score']>=p['parents'][r['index']]['original'][role]for r in rr),
            first_point_reasons={k:sum(r['first_playable_point']['reason']==k for r in rr)
                for k in ('arm_fault','opponent_miss','timeout')})
    paired=[]
    for c in p['parents']:
        d=[]
        for j in range(3):
            a=next((r for r in rows if r['index']==c['index']and r['alternate']==j and r['role']=='stock'and r['complete']),None)
            b=next((r for r in rows if r['index']==c['index']and r['alternate']==j and r['role']=='opener'and r['complete']),None)
            if a and b:d.append(b['score']-a['score'])
        per={}
        for role in p['roles']:
            v=[r['score']for r in rows if r['index']==c['index']and r['role']==role and r['complete']]
            per[role]=dict(original=c['original'][role],scores=v,median=median(v)if v else None,
                at_least_original=sum(x>=c['original'][role]for x in v))
        paired.append(dict(id=c['id'],deltas=d,wins=sum(x>0 for x in d),losses=sum(x<0 for x in d),ties=d.count(0),per_role=per))
    out=dict(protocol=P.filehash(ROOT/'protocol.json'),rows=rows,pending=pending,errors=errors,all_pass=not errors,
        complete=not pending and len(rows)==72,summary=summary,paired=paired,
        cpu_s=process_time()-cpu,wall_s=perf_counter()-wall,
        scope='Read-only actual native receipts. Source prefix physical identity and current signed optical/body inputs; no additional physics roll or policy query.')
    import json
    (ROOT/'incoming-audit.json').write_text(json.dumps(out,separators=(',',':'),allow_nan=False))
    print('TT591 audit',len(rows),'pending',len(pending),'errors',errors[:8],flush=True)
    if errors or require_complete and not out['complete']:raise SystemExit(1)


if __name__=='__main__':
    a=ArgumentParser(description=__doc__);a.add_argument('--require-complete',action='store_true');q=a.parse_args();run(q.require_complete)
