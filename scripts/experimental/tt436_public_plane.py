"""Audit a widely visible one-plane earned-departure label on actual TT431 mirrors."""

from dataclasses import replace

import numpy as np

from . import tt436_paired_effect_transfer as a
from .tt4_transfer_trial import _hash, _read, _write

DEST=a.ROOT/'one-plane.json'
OPTICS_NAMES=('x_m','early_crossing_ticks','z_m','paid','powered')


def true_crossing(z):
    return z['outgoing_optical']['crossings'][1]


def replace_target(c,plus,minus):
    p,m=true_crossing(plus),true_crossing(minus)
    if p is None or m is None:
        y=np.full(3,np.nan)
    else:
        # Difference in exact public fitted plane crossing; the signed speed proxy is
        # earlier arrival at the *same* downstream plane, not a guessed impact time.
        t,x,z=.5*(np.asarray(p)-m)
        y=np.array([x,-t,z])
    return replace(c,value=np.r_[y,c.value[-2:]])


def run():
    a.seal(); C,T=a.load();gen=[_read(f) for f in a.FILES]
    eps=.025
    source=_read(a.BASE)
    prov=_read(a.t.PLAN)
    cases=prov['source_roles']['train']+prov['source_roles']['validate']
    zeros={z['id']:v for z,v in zip(cases,source['rows'],strict=True)}
    yy=[]; zz=[];i=0;j=0
    for d in gen:
        for p in range(4):
            for k in range(len(d['roster'])):
                z=replace_target(C[i],d['physical'][2*p+1][k],d['physical'][2*p+2][k])
                yy.append(z);i+=1
        for v in d['validation']:
            z=replace_target(T[j],v,zeros[T[j].release]);zz.append(z);j+=1
    def association(raw,plane):
        n=len(raw)
        apo={}
        for i,key in enumerate(('paid','powered'),3):
            goods=[k for k,w in enumerate(raw) if w.value[i]]
            airborne=[k for k in goods if np.isfinite(plane[k].value[:3]).all()]
            apo[key]=dict(all_flips=len(goods),visible_one_plane=len(airborne),
                n_distinct_releases=len(set(raw[i].release for i in goods)),
                reward_favors_native_forward_faster=int(sum(np.sign(raw[k].value[i])==np.sign(raw[k].value[1]) for k in goods)),
                reward_favors_native_upward_faster=int(sum(np.sign(raw[k].value[i])==np.sign(raw[k].value[2]) for k in goods)),
                reward_favors_higher_plane=int(sum(np.sign(raw[k].value[i])==np.sign(plane[k].value[2]) for k in airborne)),
                reward_favors_earlier_plane=int(sum(np.sign(raw[k].value[i])==np.sign(plane[k].value[1]) for k in airborne)))
        index=[i for i in range(n) if np.isfinite(plane[i].value[:3]).all() and abs(raw[i].value[1])>.04]
        apo['native_proxy']=dict(n=len(index),early_crossing_sign_matches_native_forward=int(sum(
            np.sign(plane[i].value[1])==np.sign(raw[i].value[1]) for i in index)))
        return apo
    checks={}
    for label,data,both in [('unseen_release',None,False),('unseen_release_and_generation',None,True),
                            ('optimizer_excluded_archives',zz,False)]:
        checks[label]={}
        for tag in a.MODELS:
            rows=a.predictions(yy,data,tag,both)
            # Meaningful signed effects thresholds are 1 mm of lateral, .05 clock
            # in arrival time or 1 mm of height. Report both onset association and
            # physical sizes, not nominal positive fits scored on numerical noise.
            report={}
            for j,k in enumerate(OPTICS_NAMES):
                ii=[z for z in rows if z['measured'][j] is not None]
                obs=np.array([z['measured'][j] for z in ii]);pred=np.array([z['estimate'][j] for z in ii]);ids=np.array([z['release'] for z in ii])
                if not len(obs):continue
                w=np.array([1/np.sum(ids==sel) for sel in ids]);w/=w.sum()
                nzero=abs(obs)>[.001,.05,.001,0.,0.][j]
                report[k]=dict(n=len(obs),rms=float(np.sqrt(w@((pred-obs)**2))),zero=float(np.sqrt(w@(obs**2))),
                         sign_correct=int(np.sum(np.sign(obs[nzero])==np.sign(pred[nzero]))),sign_cases=int(nzero.sum()))
            checks[label][tag]=report
    combined=dict(sources=_hash(a.RESULT),readout_sha256=_hash(a.PLAN),mode='one public post-turn plane, actual earlier clock & height',
                  relationship_mirrors=association(C,yy),relationship_external=association(T,zz),predictions=checks)
    _write(DEST,combined)
    print('TT436 one plane mirrors',combined['relationship_mirrors'],flush=True)
    print('TT436 one plane outside mirrors',combined['relationship_external'],flush=True)
    for k,v in checks.items():
        print(k,{s:{j:(round(p['rms']/p['zero'],2),p['sign_correct'],p['sign_cases'])
                     for j,p in d.items()} for s,d in v.items()},flush=True)
    return combined


if __name__=='__main__':
    run()
