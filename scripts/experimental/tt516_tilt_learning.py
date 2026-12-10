"""Learn one conservative public action-effect readout from signed physical pairs."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.special import softmax
from . import tt516_tilt_trials as T
from .tt4_transfer_trial import _hash,_read,_write

C=T.C
OUT=C.ROOT/'readout.json'
ROWS=C.ROOT/'readout-comparison.json'
SCALE=np.array([.65,.65,.55,.60])
MIN_NEIGHBORS=3

def ordinary(exclude):
    p=_read(C.CORPUS)
    return [dict(id=z['id'],kind=r['kind'],key=r['cut']['key']) for z in p['rows']
            if z['source']!='family' and z['id'] not in exclude
            for r in z['receipt'] if r['cut'] is not None and r['kind'] in C.KINDS]


def fit_prior(z):
    X=np.asarray([r['key'] for r in z]);ids=np.array([r['id'] for r in z])
    y=np.asarray([C.KINDS.index(r['kind']) for r in z]);one=np.eye(len(C.KINDS))[y]
    strata=np.bincount(y,minlength=len(C.KINDS));models=[]
    for i in set(ids):
        m=ids==i;w=C.fit_labels(X[~m],y[~m],ids[~m]);f=np.bincount(y[~m],minlength=len(C.KINDS))/(~m).sum()
        p=softmax(np.c_[np.ones(m.sum()),X[m]]@w,axis=1)
        models.append([np.sum((p-one[m])**2),np.sum((f-one[m])**2)])
    mse=np.mean(models,axis=0)
    return dict(frequencies=(strata/len(y)).tolist(),count=len(y),sum_classwise_brier_local_constant=mse.tolist(),
        coefficients=C.fit_labels(X,y,ids).tolist(),local_beats_constant=bool(mse[0]<mse[1]))


def fit(rows,doses):
    exclude={q['id'] for q in rows if q['role']!='practice'}
    usable=[dict(id=q['id'],kind=q['kind'],key=q['cue'],amount=r['amount'],gain=r['alt']-r['stock'])
            for q in rows if q['id'] not in exclude and 'cue' in q
            for r in q['comparisons'] if r['amount'] in doses and r['same_incoming'] and
            r['stock'] is not None and r['alt'] is not None and r['command_delta']>=.025]
    return dict(prior=fit_prior(ordinary(exclude)),rows=usable,doses=doses,excluded_parents=sorted(exclude),
                scale=SCALE.tolist(),minimum_support_parent_count=MIN_NEIGHBORS)


def choose(model,key):
    """Choose from the measured action magnitude and do nothing if uncertain."""
    k=np.asarray(key);p=np.asarray(model['prior']['frequencies'])
    if model['prior']['local_beats_constant']:
        p=softmax(np.r_[1.,k]@np.asarray(model['prior']['coefficients']))
    out=[]
    for d in model['doses']:
        q=[r for r in model['rows'] if r['amount']==d]
        groups=Counter(r['id'] for r in q)
        support=[(r,dist) for r in q if (dist:=float(np.sum(((np.asarray(r['key'])-k)/SCALE)**2)))<=4.]
        n=len({r['id'] for r,_ in support})
        repair=len({r['id'] for r,_ in support if r['gain']>0})
        expected=0.;effect=[]
        for j,grade in enumerate(C.KINDS):
            g=[(r['gain'],np.exp(-.5*dist)/groups[r['id']]) for r,dist in support if r['kind']==grade]
            den=sum(w for _,w in g)
            # Symmetric weak prior mean assumptions on rare repairs and spoils.
            default=-.20 if grade=='legal' else .20
            v=(default+sum(v*w for v,w in g))/(1.+den)
            expected+=p[j]*v
            effect.append(v)
        out.append(dict(dose=d,parents=n,repair_parents=repair,signed_net=float(expected),effect=effect,
                        enters=n>=MIN_NEIGHBORS and repair>=2 and expected>0.))
    good=max((r for r in out if r['enters']),key=lambda r:r['signed_net'],default=None)
    return (0. if good is None else good['dose']),out


def validate():
    p=T.seal();r=_read(T.GRADE)
    if not r['complete'] or not r['admitted']:return None
    profile=fit(r['rows'],r['admitted'])
    D=[q for q in r['rows'] if q['role']!='practice']
    z=[]
    for a in D:
        val,notes=choose(profile,a['cue']) if 'cue' in a else (0.,[])
        b=next((x for x in a.get('comparisons',[]) if x['amount']==val),None)
        comparable=bool(b and b['same_incoming'] and b['stock'] is not None and b['alt'] is not None)
        g=dict(row=a['key'],id=a['id'],leg=a['leg'],role=a['role'],kind=a['kind'],choice=val,diagnostics=notes,
               comparison=b,useful_comparison=comparable,gain=b['alt']-b['stock'] if comparable else 0.)
        z.append(g)
    primary=[q for q in z if q['role']=='independent_hold'];gains=[q for q in primary if q['gain']>0]
    losses=[q for q in primary if q['gain']<0]
    go=len({q['id'] for q in gains})>=2 and len(gains)>len(losses) and all(q['useful_comparison'] for q in primary if q['choice'])
    d=dict(plan=_hash(T.RULE),contrast=_hash(T.GRADE),entrance='fixed unchanged phased TT503',
           gate='At least two independent new legal receipts and positive net with all invoked comparisons resolved.',
           accepted=go,validation=z,unselected_prior=profile['prior'])
    _write(OUT,profile);_write(ROWS,C.servo.util.normalize(d));return d

if __name__=='__main__':
    a=ArgumentParser(description=__doc__);a.parse_args()
    d=validate();print('readout not enrolled' if d is None else f"TT516 readout physical validation accepted: {d['accepted']}")
