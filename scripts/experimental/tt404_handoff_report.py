"""Grade physical takeovers and fresh withdrawal without adding a plant job."""
from collections import Counter

import numpy as np

from . import tt404_center_handoff as t
from .tt4_transfer_trial import _hash, _read, _write


def study():
    p=t.seal();f=_read(t.FIT);bench=t.center.mixed.h.finished;rows={};prefix=[]
    a,b=[bench(t.ROOT/f'practice-{k}.json.gz',t.N) for k in ('base','teach')]
    if a['cards']!=b['cards'] or a['cards']!=p['decks']['practice']['assessment']:raise ValueError('Not the real paired training starts')
    for u,v in zip(a['rows'],b['rows'],strict=True):
        w=v['tt404']['attempts'];n=w[0]['tick'] if w else len(v['actions']);same_length=len(u['actions'])>=n
        en=v['tt404']['sensor']; base=u['tt386']['sensor'];
        diffs=np.asarray(v['actions'][:n])-u['actions'][:n] if same_length else None
        err=float(np.abs(diffs).max(initial=0.)) if diffs is not None else None
        enc=np.array([x['q'] for x in en[:n+1]]);observed=np.array([x[2] for x in base[:n+1]]);
        e=float(np.abs(enc-observed).max(initial=0.)) if enc.shape==observed.shape else None
        cut=lambda x:[s for s in x['events'] if s['time']<=n/60.+1e-9]
        if len(w)>t.COACHED_OFFERS or (w and (err is None or err>1e-10 or e is None or e>1e-9 or cut(u)!=cut(v))):
            raise ValueError('Teacher did not start from the unassisted pupil’s physically reached prefix')
        prefix.append(dict(id=v['shot']['id'],first_teacher_clock=w[0]['tick'] if w else None,pre_teacher_control_max_diff=err,
                           before_and_at_first_handoff_encoders_max_diff=e,native_before_exact_when_reached=cut(u)==cut(v)))
    result=dict(protocol=_hash(t.PLAN),practice=f,prefix_verified=prefix,assessment={})
    if f['enough']:
        for scope in ('central','wide'):
            saves={};exact={};counts={};stops={};sizes={}
            path={k:t.ROOT/f'{scope}-{k}.json.gz' for k in ('base','corrected')}
            for k,q in path.items():
                d=bench(q,t.N)
                if d['cards']!=p['decks'][scope]['assessment'] or any(r['searches'] or r['tt386']['candidate_rollouts'] or
                    r['tt386']['policy_sha256']!=(f['model_sha256'] if k=='corrected' else _hash(t.center.MODEL))for r in d['rows']):
                    raise ValueError('Teacher, wrong policy, or wrong raw seed entered held play')
                s=[t.physical.tally(r,scope) for r in d['rows']];exact[k]=[x.pop('exact_inputs') for x in s];counts[k]=Counter();
                for x in s:counts[k].update(x['counts'])
                sizes[k]=[r['return_count'] for r in s];stops[k]=dict(Counter(x['outcome'] for x in s));saves[k]=s
            shared=[]
            for c,a,b in zip(p['decks'][scope]['assessment'],exact['base'],exact['corrected'],strict=True):
                shared.extend(dict(id=c['id'],leg=i[0],arrival=i[1],before=a[i]['grade'],after=b[i]['grade'],
                                 before_answer=a[i]['powered_answer'],after_answer=b[i]['powered_answer']) for i in sorted(a.keys()&b.keys()))
            m={k:np.array(a) for k,a in sizes.items()};deltas=m['corrected'][:,0]-m['base'][:,0]
            outcome={k:dict(scores=v.tolist(),total=v.sum(axis=0).tolist(),own_median=float(np.median(v[:,0])),
                            five=int(sum(v[:,0]>=5)),fifteen=int(sum(v[:,0]>=15)),counts=dict(counts[k]),natural_stops=stops[k]) for k,v in m.items()}
            result['assessment'][scope]=dict(comparison=outcome,release_delta=deltas.tolist(),exact_receipts=shared,all_offers=saves,
                                               source_sha256={k:_hash(a) for k,a in path.items()})
            print('TT404',scope,outcome,'delta',deltas.tolist(),flush=True)
    else:result.update(unopened='Too few successful physically answered coached returns. No change to the sealed course.')
    _write(t.ROOT/'results.json',result)


if __name__=='__main__':study()
