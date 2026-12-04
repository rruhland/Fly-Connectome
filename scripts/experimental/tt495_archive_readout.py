"""Descriptive checks after TT495's frozen rule, no new decisions or simulation."""
from collections import Counter
from pathlib import Path

import numpy as np

from . import tt495_signed_contact as fit
from .tt4_transfer_trial import _hash, _read, _write

OUT = fit.corpus.ROOT / 'readout.json'


def ordinary(rows):
    visible = [r for r in rows if r['V'] is not None and r['pred']['impulse'] is not None]
    goal = np.array([r['V'] for r in visible]); legal = np.array([r['legal'] for r in rows]);
    q = np.array([np.mean([z['V'] for z in visible if r['id']!=z['id']],axis=0) for r in visible]);
    mean = np.array([np.mean([z['legal'] for z in rows if r['id']!=z['id']]) for r in rows]);
    error = lambda p: np.sqrt(np.mean((np.array(p)-goal)**2,axis=0))
    brier = lambda p: np.mean((np.asarray(p)-legal)**2)
    return dict(rows=len(rows), release_n=len({z['id'] for z in rows}), public_V=len(visible), legal=int(np.sum(legal)),
                measured_fault=sum(not r['legal'] for r in visible), no_visible_departure=len(rows)-len(visible),
                absolute_rms=dict(incidence_mean=error(q), **{k:error([r['pred'][k] for r in visible]) for k in ('impulse','generic')}),
                legal_brier=dict(incidence_mean=brier(mean), **{k:brier([r['p'][k] for r in rows]) for k in ('impulse','generic')}))


def factual_only(nominal,groups):
    result=[]
    for g in groups:
        i=g['id'];grade=fit.outcome_model(nominal,[],i);G=[]
        M={k:fit.response_model(nominal,[],i,k) for k in ('impulse','generic')}
        for m in [g['control'],*g['options']]:
            r=m['row'];v={k:fit.estimate(m,b,k) for k,b in M.items()};
            G.append(dict(action=r.get('option',-1), legal=r['legal'], powered=r['powered'], point_legal=r['point_legal'],
                          V=m['V'], pred=v, p={k:fit.legal_probability(m,x,grade) for k,x in v.items()}))
        result.append(dict(id=i,leg=g['leg'],source=g['source'],branches=G))
    return result


def run():
    fit.seal();D=_read(fit.RESULT); C=fit.corpus.run();D2=factual_only(*fit.whole_group(C));
    R={k:fit.sums(fit.rank([g for g in D2 if g['source']=='observed'],k)) for k in ('impulse','generic')}
    paired=fit.paired_rows(D2); F=ordinary(D['factual']); K={(r['source'],r['id']):r for r in D['matched']};
    J=(('observed',8845),('early',8845),('observed',12221),('observed',4269),('p1',15365),('observed',6573),('observed',12013))
    outcomes=[]
    for k,i in J:
        r=K[k,i];outcomes.append(dict(source=k,id=i,receipt=r['leg']+1,
            rows=[{key:z[key] for key in ('action','legal','powered','point_legal','point_seconds','p')} for z in r['branches']],
            choices={a:next(z['choice'] for z in results if (z['source'],z['id'])==(k,i)) for a,results in D['decisions'].items()}))
    res=fit.normalize(dict(schema='tt495-posthoc-control-and-long-physical-pairs',
         provenance=dict(reader=_hash(Path(__file__)),identification=_hash(fit.RESULT),protocol=_hash(fit.RULE)),
         factual=F, factual_only_late=R, factual_only_signed=fit.metrics(paired,('observed',)),
         novel_award_counts_provided_by_referee=Counter((str(q['legal'])+'|'+str(q['powered'])) for q in C['factual']),
         long_point_pairs=outcomes))
    _write(OUT,res);print('TT495 descriptive factual-only late',res['factual_only_late'],flush=True);return res


if __name__=='__main__':run()
