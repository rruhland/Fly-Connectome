"""Recover sparse perturbation effects using actual stereo pre-flight continuity."""

import argparse
from pathlib import Path

import numpy as np

from . import tt277_signed_echo as initial
from .tt4_transfer_trial import _hash, _read, _write

ROOT = initial.ROOT
PLAN = ROOT/'innovation-protocol.json'
OUTPUT = ROOT/'innovation.json'
DEVIATION_M = .017
BODY_M = .127


def seal():
    prior = _read(ROOT/'results.json')
    files = [ROOT/(case['label']+'-public.json.gz') for case in prior['readouts']]
    book = dict(schema='tt277-continuity-template-sparse-echo',sources={str(f):_hash(f)
                 for f in (*files,ROOT/'results.json',Path(__file__))},
                labels='Second optical estimator, after v1 exposed the limited post-event camera window. '
                       'Fit the incident continuation from four or more raw observations already past the '
                       'visible bounce and before the late gap. Infer the earliest two persistent innovations '
                       'under a physically continuous outgoing model near the encoder blade. '
                       'Do not assume the longitudinal velocity becomes positive. Two uncertain/unavailable '
                       'observations remain censored. This reuses the same known training/audit data, not a new '
                       'held qualification of the observer. No true native events or clocks enter the fit.',
                criteria='Independent no-contact tapes must both stay unbroken and stock repeat be exact. '
                         'Require an antithetic pair whose two views have separated lateral intervals and agree '
                         'in recorded sign order. Never estimate a five-axis response matrix from one or two pairs. '
                         'Only the verified supported drive subspace may authorize small new real proposals.')
    if PLAN.exists() and book!=_read(PLAN):
        raise ValueError('Changed sparse training method')
    if not PLAN.exists():
        _write(PLAN,book)
    return book


def observe(d):
    x=np.asarray(d['stereo'],dtype=float).reshape(-1,4)
    enc=np.asarray(d['encoders'],dtype=float).reshape(-1,10)
    t,p=x[:,0]/60.,x[:,1:4]
    before=np.flatnonzero((p[:,1] <= -.86) & (p[:,1]>=-1.445) & (x[:,0]<=d['gate']+8))
    if len(before)<4 or np.max(np.diff(t[before]))>.041:
        return dict(kind='unresolved',reason='too_little_postbounce_preblade_data')
    h=before[-1]
    now=t[h]
    base=t[before]-now
    acc=initial.acceleration(initial.velocity(t[before],p[before]))
    f=initial.linear(base,p[before]-.5*base[:,None]**2*acc)
    fit=f[0]+base[:,None]*f[1]+.5*base[:,None]**2*acc
    uncertainty=float(np.sqrt(np.mean(np.sum((fit-p[before])**2,axis=1))))
    if uncertainty>.006:
        return dict(kind='unresolved',reason='unreliable_preimpact_continuation')
    def projection(z):
        z=np.asarray(z)-now
        return f[0]+z[...,None]*f[1]+.5*z[...,None]**2*acc
    err=np.linalg.norm(p-projection(t),axis=1)
    late=np.arange(h+1,len(t))
    if len(late)>=3 and p[late[-1],1]<-1.70 and np.max(err[late])<DEVIATION_M:
        return dict(kind='observed_through_flight',early_fit_rms_m=uncertainty,
                    max_late_innovation_m=float(np.max(err[late])),late_photos=len(late))
    altered=None
    for i in late[:-1]:
        if t[i+1]-t[i] <= .067 and min(err[i],err[i+1])>=DEVIATION_M:
            altered=int(i)
            break
    if altered is None:
        return dict(kind='unresolved',reason='no_two_persistent_innovations')
    # Use at most four immediately following photos. No ray observation is
    # attributed to the collision by looking up its physical contact time.
    ids=np.arange(altered,min(altered+4,len(p)))
    if len(ids)>2:
        spans=np.diff(t[ids])
        if np.max(spans)>.067:
            ids=ids[:np.flatnonzero(spans>.067)[0]+1]
    if len(ids)<2 or t[ids[-1]]-t[ids[0]]>.115:
        return dict(kind='unresolved',reason='postimpact_coverage_gap')
    v0=initial.velocity(t[ids],p[ids])
    a1=initial.acceleration(v0)
    start=max(t[altered-1]-.015,now)
    hypotheses=[]
    for cut in np.linspace(start,t[altered]-.0015,28):
        u=t[ids]-cut
        o=projection(cut)
        estimated_body=np.array([np.interp(cut,enc[:,0]/60.,enc[:,k]) for k in range(7,10)])
        gap=float(np.linalg.norm(o-estimated_body))
        if gap>BODY_M or not -1.78<o[1]<-1.25:
            continue
        lhs=p[ids]-o-.5*u[:,None]**2*a1
        v=(u@lhs)/(u@u)
        rms=float(np.sqrt(np.mean(np.sum((lhs-u[:,None]*v)**2,axis=1))))
        incoming=f[1]+(cut-now)*acc
        dv=v-incoming
        if rms>.012 or np.linalg.norm(dv)<.70:
            continue
        hypotheses.append((rms+.012*gap, dict(time_s=float(cut),available_s=float(t[ids[-1]]),
                              outbound=v.tolist(),incident=incoming.tolist(),impulse=dv.tolist(),
                              body_gap_m=gap,rms_m=rms,innovation_m=err[ids].tolist(),post_photos=len(ids))))
    if not hypotheses:
        return dict(kind='unresolved',reason='no_continuous_contact_fit')
    weight,winner=min(hypotheses,key=lambda x:x[0])
    band=np.asarray([h['outbound'] for v,h in hypotheses if v<=weight+.0022])
    return dict(kind='observed_deflection',outbound_interval=[band.min(axis=0).tolist(),band.max(axis=0).tolist()],
                early_fit_rms_m=uncertainty,**winner)


def audit():
    prepared=seal()
    previous=_read(ROOT/'results.json')
    values={}
    for row in previous['readouts']:
        d=_read(ROOT/(row['label']+'-public.json.gz'))
        fit=observe(d)
        values[row['label']]=dict(fit=fit,truth_for_audit=row['native_eval'])
        print(row['label'],fit['kind'],fit.get('outbound'),fit.get('outbound_interval'),
              fit.get('reason'),flush=True)
    good=[]
    for i in (1,3,5,7):
        a,b=[f'scout-{j:02d}' for j in (i,i+1)]
        x,y=[values[s]['fit'] for s in (a,b)]
        if x['kind']!=y['kind'] or x['kind']!='observed_deflection':
            continue
        opt=x['outbound'][0]-y['outbound'][0]
        native=values[a]['truth_for_audit']['true_after'][0]-values[b]['truth_for_audit']['true_after'][0]
        gap=max(x['outbound_interval'][0][0]-y['outbound_interval'][1][0],
                y['outbound_interval'][0][0]-x['outbound_interval'][1][0])
        good.append(dict(pair=[a,b],lateral_optical_change_mps=float(opt),native_only_lateral_mps=float(native),
                         interval_gap_mps=float(gap),qualified=bool(gap>=.23 and opt*native>0)))
    no_wrong=all(v['fit']['kind']=='observed_through_flight' for v in values.values()
                 if not v['truth_for_audit']['physical_contact'])
    passed=bool(no_wrong and previous['exact_camera_repeat'] and any(r['qualified'] for r in good))
    out=dict(protocol_sha256=_hash(PLAN),fits=values,contrasts=good,passes=passed)
    _write(OUTPUT,out)
    print('TT277 sparse',passed,'no-contact',no_wrong,'contrasts',good,flush=True)


if __name__=='__main__':
    audit()
