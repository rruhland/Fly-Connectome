"""Separate held same-receipt pays, actual continuation, and far faults."""
from collections import Counter

import numpy as np

from . import tt408_central_accrual as t
from .tt4_transfer_trial import _hash, _read, _write


def study():
    p=t.seal();past=t.CURRENT;training=[]
    for scope in t.BLOCKS:
        path=t.ROOT/(scope+'.json.gz'); tape=t.center.mixed.h.finished(path,t.N);r=_read(t.ROOT/(scope+'-credit.json'))
        target=r['endpoint']; dest=type(t.ROOT)(target)
        if (r['protocol']!=_hash(t.PLAN) or r['source_tape_sha256']!=_hash(path) or r['input_sha256']!=_hash(past)
            or r['endpoint_sha256']!=_hash(dest) or any(a['tt408']['entrance']!=_hash(past) for a in tape['rows'])):
            raise ValueError('Wrong teacher labels or student induction chronology')
        with np.load(past) as a,np.load(dest) as b:
            n=len(a['groups'])
            if len(b['groups'])!=n+r['written_rows'] or any(not np.array_equal(a[k],b[k][:n]) for k in a.files):
                raise ValueError('An earlier physical lesson was replaced')
        C=Counter(); actual=Counter(); results=[]
        for a in r['points']:
            actual.update(a['actual']['counts']);ti=a['actual']['return_count'];results.append(ti)
            mem={z['leg']:z for z in a['actual']['tape_receipts']}
            for z in a['eligible']:
                if not z['verified_native_delivery']:continue
                typ='invited' if z['invited'] else 'after_budget' if z['exhausted_budget'] else 'draw_withheld'
                C.update({typ+'/delivered':1,typ+'/paid':z['own_paid'],typ+'/answered':z['answered'],
                          typ+'/open_delivered':z['prior_own']==0,typ+'/open_paid':z['prior_own']==0 and z['own_paid'],
                          typ+'/later_delivered':z['prior_own']>0,typ+'/later_paid':z['prior_own']>0 and z['own_paid'],
                          typ+'/touched_fault':mem[z['prior_own']]['grade']=='touched_fault'})
        training.append(dict(scope=scope,earned_packets=r['actual_paid_packets'],written_rows=r['written_rows'],
                             accumulated_rows=n+r['written_rows'],outcomes=results,counts=dict(actual),invitation_truth=dict(C),
                             source_sha256=_hash(path),endpoint_sha256=_hash(dest),all_points=r['points']))
        past=dest
    held={};inputs={};sources={};stopped={}
    for k,bank in (('entry',t.CURRENT),('accrued',past)):
        path=t.ROOT/f'held-{k}.json.gz';d=t.center.mixed.h.finished(path,t.N_HELD)
        if d['cards']!=p['decks']['held']['assessment'] or any(a['tt386']['candidate_rollouts'] or a['searches'] or
            a['tt386']['runtime_training_only_observer'] or a['tt386']['policy_sha256']!=_hash(bank) for a in d['rows']):
            raise ValueError('The held cohort was screened, shown a teacher, or acted with a different bank')
        a=[t.physical.tally(r,'central') for r in d['rows']];inputs[k]=[x.pop('exact_inputs') for x in a];c=Counter()
        for r in a:c.update(r['counts'])
        sc=np.array([x['return_count'] for x in a]);n=sc[:,0];x=[z for r in a for z in r['receive_lines']]
        c.update(dict(later_paid=c['paid']-c['opening_paid'],later_delivery=c['actual_far_delivery']-c['actual_far_opening']))
        for r in a:
            for recv in r['tape_receipts']:
                if recv['grade'] in ('touched_fault','untouched'):
                    c[f'{"opening" if recv["leg"]==0 else "later"}/{recv["grade"]}']+=1
        held[k]=dict(score=sc.tolist(),own_far_total=sc.sum(axis=0).tolist(),median=float(np.median(n)),two=int(sum(n>=2)),
                     five=int(sum(n>=5)),fifteen=int(sum(n>=15)),maximum=int(max(n)),counts=dict(c),
                     receiver_line_quantiles=t.physical.limits(x),points=a,safety_caps=sum(r['outcome'] not in ('point','timeout','let') for r in a))
        sources[k]=_hash(path)
    shared=[]
    for c,a,b in zip(p['decks']['held']['assessment'],inputs['entry'],inputs['accrued'],strict=True):
        shared.extend(dict(id=c['id'],leg=key[0],arrival_sha256=key[1],prior=a[key]['grade'],after=b[key]['grade'],
                           prior_powered=a[key]['powered_answer'],after_powered=b[key]['powered_answer']) for key in sorted(a.keys()&b.keys()))
    delta=(np.array(held['accrued']['score'])-np.array(held['entry']['score']))[:,0]; rng=np.random.default_rng(t.SEED+18)
    meta=dict(delta=delta.tolist(),better=int(sum(delta>0)),worse=int(sum(delta<0)),ties=int(sum(delta==0)),
              paired_mean=float(delta.mean()),descriptive95=np.quantile(rng.choice(delta,size=(10000,len(delta)),replace=True).mean(1),[.025,.975]).tolist())
    _write(t.ROOT/'results.json',dict(protocol_sha256=_hash(t.PLAN),training=training,held=held,held_tapes_sha256=sources,paired=meta,exact=shared))
    print('TT408 new held',[(k,r['own_far_total'],r['median'],r['five'],r['fifteen']) for k,r in held.items()],meta,flush=True)


if __name__=='__main__':study()
