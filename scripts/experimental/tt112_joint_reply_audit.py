"""Archive-only cross-context test of joint outgoing usefulness and risk."""

from pathlib import Path

import numpy as np

from . import tt112_motor_utility as short
from .tt4_transfer_trial import _hash, _read, _write


PRED=Path('artifacts/tt82_partner_model')
NAMES=('next_legal','ordinary_height','not_center_low')


def observed(g):
    h,x=g['geometry'][:2]
    return [g['landed'],h>=1.047,not(h<1.00 and abs(x)<.10)]


def group(stock):
    d=_read(short.paired.OUT[stock]); raw=_read(short.ROOT/f'{stock}.json.gz')
    index={r['id']:r for r in d['rows']}
    sim={r['id']:r for r in _read(PRED/f'forecast-{stock}.json')['rows']}
    rows=[]
    for r in raw['rows']:
        s=r['spec']; i=s['id']; q=index[i]
        if r['observed']['input'] is None or q['pair_index']!=s['index']:
            raise ValueError('Changed observed or archived scope')
        a,b=q['branches']
        if len(a)!=6 or [u['goal'] for u in a]!=[v['goal'] for v in b]:
            raise ValueError('Expected six identical independently powered targets')
        labels=np.array([[observed(t) for t in v] for v in (a,b)])
        oracle=[]
        for v in sim[i]['branches']:
            z=np.asarray(v['forecasts'])
            oracle.append([v['returnability'],np.mean(z[:,0]>=1.047),np.mean(~((z[:,0]<1.00)&(abs(z[:,1])<.10)))])
        rows.append(dict(id=i,state=r['observed']['input'],rate=[short.action(u) for u in s['first_head']],
                         labels=labels,oracle=oracle))
    return rows


def choose(d,support):
    return (d[:,0]>=0.) & (d[:,1]>=.15) & (d[:,2]>=-.025) & (support>=.20)


def report(policy,delta):
    out=np.where(policy[:,None],delta,0.)
    rng=np.random.default_rng(112487)
    draws=rng.integers(len(out),size=(12000,len(out)))
    return dict(switches=int(policy.sum()),actual_change_relative_to_original=out.mean(0).tolist(),
                intervals=np.quantile(out[draws].mean(1),[.025,.975],axis=0).tolist(),
                direct_gain_loss_counts=[
                    [int(np.sum(out[:,k]>0)),int(np.sum(out[:,k]<0))] for k in range(out.shape[1])])


def pairwise_direction(p,y):
    return {k:short.metrics(p[:,i],y[:,i],np.random.default_rng(1505+i)) for i,k in enumerate(NAMES)}


def resample_ceiling(all_cases):
    totals=[]; chosen=0
    for a,b in all_cases:
        diffs=[]
        for fit,test in ((slice(0,3),slice(3,6)),(slice(3,6),slice(0,3))):
            calon=a[fit]; alt=b[fit]; diff=(alt.astype(int)-calon.astype(int))
            permit=bool(np.min(diff[:,0])>=0 and diff[:,1].sum()>=1 and diff[:,2].sum()>=0)
            chosen+=permit
            gain=(b[test].astype(float)-a[test]).mean(0)
            diffs.append(gain if permit else gain*0.)
        totals.append(np.mean(diffs,axis=0))
    out=np.array(totals)
    rng=np.random.default_rng(112943)
    res=out[rng.integers(len(out),size=(14000,len(out)))].mean(1)
    return dict(independent_contexts=len(out),calibrated_halves=2*len(out),switches=chosen,mean=out.mean(0).tolist(),
                intervals=np.quantile(res,[.025,.975],axis=0).tolist(),
                note='This uses three true powered outcomes for this exact incoming ball before choosing for the other three. It is a within-context signal check, not a selector for a new context.')


def run():
    tr,he=(group(g) for g in ('train','held'))
    if {a['id'] for a in tr}&{b['id'] for b in he}:raise ValueError('Cross-release validation required')
    extraction=lambda a:tuple(np.asarray([r[k] for r in a]) for k in ('state','rate','labels','oracle'))
    st,at,yt,ot=extraction(tr);sh,ah,yh,oh=extraction(he)
    diff=lambda z:z[:,1]-z[:,0]
    # The fit reverses arm order so a positive value always favors the alternative.
    c=short.Credit(st,at[:,::-1],diff(yt.mean(2)))
    pred=c.contrast(sh,ah[:,::-1])@c.coef
    support=np.array([c.utility(s,a)[1].min() for s,a in zip(sh,ah,strict=True)])
    truth=diff(yh.mean(2))
    oracle=diff(oh)
    causal=choose(pred,support)
    private=choose(oracle,np.ones(len(oracle)))
    older={}
    for g in ('held','train'):
        d=_read(short.paired.OUT[g])
        older[g]=np.asarray([[[observed(v) for v in a] for a in r['branches']] for r in d['rows']])
    split_all=resample_ceiling(np.concatenate(tuple(older.values()),axis=0))
    split_held=resample_ceiling(older['held'])
    records=[]
    for i,r in enumerate(he):
        records.append(dict(id=r['id'],observed=truth[i].tolist(),public_six_clock=pred[i].tolist(),
                            private_achieved_departure=oracle[i].tolist(),minimum_pair_support=float(support[i]),
                            public_switch=bool(causal[i]),private_switch=bool(private[i])))
    census=dict(TT55_release_forks=sum(len(v) for v in older.values()),TT55_true_common_draw_pairs=6*sum(len(v) for v in older.values()),
                TT112_cross_context_fit=len(tr),TT112_cross_context_test=len(he),
                TT55_six_draw_pairs_reused_on_TT112_contexts=6*(len(tr)+len(he)))
    out=dict(scope='Read-only TT55 + TT82 + TT112 comparison. No native reruns. The private input is an after-impact different-draw estimate and must not choose a current action.',
             order=NAMES,census=census,train=_hash(short.ROOT/'train.json.gz'),held=_hash(short.ROOT/'held.json.gz'),
             source_archive={g:_hash(short.paired.OUT[g]) for g in older},
             private_forecasts={g:_hash(PRED/f'forecast-{g}.json') for g in older},
             public_sign_effect=pairwise_direction(pred,truth),private_sign_effect=pairwise_direction(oracle,truth),
             public_joint_rule=report(causal,truth),private_joint_rule=report(private,truth),
             exact_same_context_six_draw_split_all=split_all,exact_same_context_six_draw_split_held=split_held,held_cases=records)
    _write(short.ROOT/'joint-reply-audit.json',out)
    print({k:v for k,v in out.items() if k not in ('held_cases','scope','train','held','source_archive','private_forecasts')},flush=True)


if __name__=='__main__':run()
