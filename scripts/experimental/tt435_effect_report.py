"""Audit receipt matching, acquisition timing and teacher-free complete game transfer."""
from collections import Counter

import numpy as np

from . import tt435_sequential_effects as t
from .tt4_transfer_trial import _hash,_read,_write
from .tt111_course_report import paired_delta


def contacts(rows):
    total=Counter();v=[r['own'] for r in rows]
    for r in rows:
        if not any(e['kind']=='point' for e in r['events']):
            raise ValueError('A completed point is required')
        s=t.MP.audit(r['events'],opening_side=1);P=r['placements'];o=P['delivered']
        if s['learner']!=r['own'] or s['opponent']!=r['far'] or len(o)!=r['far'] or sum(x['near_landed'] for x in o)!=r['own']:
            raise ValueError('Actual point does not match signed physical evidence')
        c={'own':r['own'],'far':r['far'],'powered':r['paid_power'],'target_legal':r['opening_paid'],
           'opening_delivered':r['opening'] is not None,
           'no_opening':r['opening'] is None,'touched_fault':sum(not x['near_landed'] and bool(x['near_contact']) for x in o),
           'untouched':sum(not x['near_landed'] and x['near_contact'] is None for x in o),
           'factual_actual_changed_ticks':r['actual_changed_ticks'],
           'physical_point_cpu_s':r['physical_cpu_s'],'actual_point_s':r['actual_point_s'],
           'eligible_far_failure':r['far_fail'].get('eligible',0),'unfed_far_request':r['far_fail'].get('no_feed',0)}
        total.update(c)
        for a in r['new']['actual_signed_probes']:
            z=[a['plus'],a['minus']]
            if z[0]['fingerprint']!=z[1]['fingerprint']:raise ValueError('Mislabelled paired causal outcome')
            total.update(dict(exact_physical_probe_pairs=1,probe_cpu_s=a['probe_cpu_s'],
                              resolved_probe_pair=all(q['stop']!='censored' for q in z),
                              both_confirmed_height=all(q['optical']['crossings'][1] is not None for q in z),
                              both_confirmed_partial=all(q['optical']['observed_forward_m'] is not None for q in z),
                              any_untouched=any(q['untouched'] for q in z),
                              both_untouched=all(q['untouched'] for q in z),
                              physical_pay_difference=z[0]['paid']!=z[1]['paid'],
                              physical_answer_difference=z[0]['answer']!=z[1]['answer'],
                              signed_encoder_change_gt_1mrad=bool(all(q['q3'] is not None for q in z) and
                                np.max(np.abs(np.asarray(z[0]['q3'])-z[1]['q3']))>.001)))
    return dict(scores=v,far=[x['far'] for x in rows],median=float(np.median(v)),zeros=sum(i==0 for i in v),
                five=sum(i>=5 for i in v),ten=sum(i>=10 for i in v),counts=dict(total))


def weights(keys,k,scale):
    return np.exp(-scale*np.sum((keys-np.asarray(k))**2,axis=1))


def learn_account(role,rows):
    p=t.initial() if role=='carried' else dict(outcome=[],body=[])
    c,b=list(p['outcome']),list(p['body']);body=[];pay=[];opt=[]
    for i,r in enumerate(rows):
        if r['before']!=dict(outcome=len(c),body=len(b)):
            raise ValueError('A new physical point did not begin from its immediately prior experience')
        if c or b:
            model=t.Effect(c,[dict(x,dq=x['dq'][:5]) for x in b])
            for v in r['new']['body']:
                if not len(model.bk):continue
                w=weights(model.bk,v['key'],.2)
                a=np.linalg.solve(model.du.T@(w[:,None]*model.du)+.025*np.eye(5),model.du.T@(w[:,None]*model.dy))
                actual=np.asarray(v['dq'][:5]);pred=np.asarray(v['du'])@a
                body.append(dict(id=r['id'],game=i+1,leg=v['leg'],untouched=v['untouched'],
                                 error=float(np.linalg.norm(pred-actual)),zero=float(np.linalg.norm(actual))))
            for v in r['new']['outcome']:
                if not len(model.k):continue
                w=weights(model.k,v['key'],.26)
                W=model.w;d=np.asarray(v['dw'])/.22
                y=.5*(model.pay[:,0]-model.pay[:,1])
                pred=float(d@np.linalg.solve(W.T@(w[:,None]*W)+.95*np.eye(40),W.T@(w*y)))
                ss=[v[k] for k in ('plus','minus')];yes=.5*(float(ss[0]['paid']+.7*ss[0]['answer'])-float(ss[1]['paid']+.7*ss[1]['answer']))
                pay.append(dict(id=r['id'],game=i+1,pred=pred,actual=yes))
                zz=model.o[:,:,0];m=np.isfinite(zz).all(1)
                if not m.any() or any(s['departure'][0] is None for s in ss):continue
                xx=W[m];ww=w[m];dz=.5*(zz[m,0]-zz[m,1]);label=.5*(ss[0]['departure'][0]-ss[1]['departure'][0])
                pred=float(d@np.linalg.solve(xx.T@(ww[:,None]*xx)+.95*np.eye(40),xx.T@(ww*dz)))
                opt.append(dict(id=r['id'],game=i+1,height_difference_m=label,pred=pred))
        c.extend(r['new']['outcome']);b.extend(r['new']['body'])
    return dict(end=dict(outcome=len(c),body=len(b)),encoder=body,pay=pay,optical_height=opt)


def pair(a,b):
    if [x['id'] for x in a]!=[x['id'] for x in b]:raise ValueError('No paired measured release')
    rows=[];ledger=Counter()
    for x,y in zip(a,b,strict=True):
        A=np.asarray(x['actions']);B=np.asarray(y['actions']);n=min(len(A),len(B))
        change=np.flatnonzero(np.any(A[:n].view(np.uint64)!=B[:n].view(np.uint64),axis=1))
        first=int(change[0]) if len(change) else n if len(A)!=len(B) else None
        src={ (z['leg'],t.C.mixed.h.arrival(x['events'],z)):z for z in x['placements']['delivered']}
        receipts=[]
        for z in y['placements']['delivered']:
            j=z['leg'];h=t.C.mixed.h.arrival(y['events'],z)
            orig=src.get((j,h))
            if orig is None or first is not None and first<z['far_contact']['step']:continue
            signs=[orig['near_landed'],z['near_landed']]
            answered=[bool(p and any(v['leg']==j+1 for v in r['placements']['delivered'])) for p,r in zip(signs,(x,y),strict=True)]
            r=dict(leg=j,incoming=h,paid=signs,answered=answered,
                   near_touch=[bool(w['near_contact']) for w in (orig,z)])
            receipts.append(r)
            op='initial' if not j else 'later'
            code=lambda q:''.join(str(int(z)) for z in q)
            ledger[op+'_pay_'+code(signs)]+=1;ledger[op+'_answer_'+code(answered)]+=1
        rows.append(dict(id=x['id'],scores=[x['own'],y['own']],same_receipts=receipts,first_changed=first))
    def gains(kind):
        return [dict(id=r['id'],leg=e['leg'],ordinal=i+1) for i,r in enumerate(rows) for e in r['same_receipts']
                if not e[kind][0] and e[kind][1] and (e['answered'][1] if kind=='paid' else True)]
    return dict(score_delta=paired_delta([r['scores'][1]-r['scores'][0] for r in rows]),
                actual_exact=dict(ledger),first_exact_new_paid_and_answered=next(iter(gains('paid')),None),
                first_exact_new_answer=next(iter(gains('answered')),None),rows=rows)


def run(partial=False):
    p=t.seal();final={}
    for stage in t.N:
        rows={}
        if not all((t.ROOT/f'{stage}-{k}.json.gz').exists() for k in t.ROLES):
            if partial:break
            raise ValueError('Complete all originally assigned physical comparisons')
        for k in t.ROLES:
            f=t.ROOT/f'{stage}-{k}.json.gz';s=_read(f)
            if s['protocol']!=_hash(t.PLAN) or [r['id'] for r in s['rows']]!=[c['id'] for c in p['decks'][stage]['assessment']]:
                if partial:continue
                raise ValueError('An assessment failed or paused')
            rows[k]=s['rows']
        if len(rows)!=len(t.ROLES) and partial:break
        stats={k:dict(full=contacts(v),quarters=[contacts(v[i:i+4]) for i in range(0,len(v),4)],
                      sha256=_hash(t.ROOT/f'{stage}-{k}.json.gz')) for k,v in rows.items()}
        x={k:pair(rows['frozen'],rows[k]) for k in ('cold','carried')}
        x['carried_vs_cold']=pair(rows['cold'],rows['carried'])
        if stage=='course':
            q={k:learn_account(k,rows[k]) for k in ('cold','carried')}
            for k in ('cold','carried'):
                v=t.initial() if k=='carried' else dict(outcome=[],body=[])
                d={name:[*v[name],*(w for r in rows[k] for w in r['new'][name])] for name in ('outcome','body')}
                d.update(dict(prior_sha256=_hash(t.ARCHIVE) if k=='carried' else None,
                              base_sha256=_hash(t.start.source.BASE),policy_protocol=_hash(t.PLAN),
                              course_tape_sha256=stats[k]['sha256']))
                _write(t.ROOT/f'checkpoint-{k}.json.gz',d)
        else:q={}
        final[stage]=dict(physical=stats,exact_pairs=x,prequential=q)
        print(stage,[(k,v['full']['scores'],v['full']['median'],v['full']['counts']) for k,v in stats.items()],flush=True)
    _write(t.ROOT/'results.json',dict(protocol=_hash(t.PLAN),complete=set(final)==set(t.N),stages=final))
    return final


if __name__=='__main__':
    from argparse import ArgumentParser
    a=ArgumentParser(description=__doc__);a.add_argument('--partial',action='store_true')
    run(a.parse_args().partial)
