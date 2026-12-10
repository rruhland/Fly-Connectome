"""Fit an additive, hard pointwise-constrained direct joint correction."""
from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter,process_time

import numpy as np
from scipy.linalg import svd

from . import tt512_protected_capture as capture
from .tt4_transfer_trial import _hash,_read,_write


ROOT=capture.ROOT;RULE=ROOT/'authority-protocol.json';OUT=ROOT/'authority.json';MODEL=ROOT/'candidate.json'
WIDTH=1.60
CENTERS=12
RIDGE=.018
EPS=5.e-10
SVD_EPS=1.e-10
MODES=('constrained','unconstrained')


def seal():
    p=dict(schema='tt512-hard-current-command-expansion-v1',data_protocol=_hash(capture.PLAN),code=_hash(Path(__file__)),
           radius=WIDTH,max_centers_per_phase=CENTERS,ridge=RIDGE,residual_numeric_zero=EPS,svd_rcond=SVD_EPS,
           bits='Exact TT503 on phase zero, without a valid causal onset, outside compact support, and through all exposed old '
                'paid-point feature rows. The only numeric rounding is uniform rounding to zero at a fixed residual error floor.',
           features='Separate per-age, compact smooth radial and within-ball linear features of the current TT503 sensor key '
                    'plus already validated TT506 public onset/change coordinates. Centers come only from physically earned '
                    'phase rows on the two exact corrected opening trials. No lookup of release IDs or unissued plans.',
           fit='Constrained and unconstrained ridge see the same data and the same bounded features. For constrained use W=N B, '
               'where N spans the numerical nullspace of the full protected feature matrix. Train against actual issued winning '
               'controls minus TT503 evaluated on the same already observed physical packet. All failure/harms are kept in '
               'diagnostics, never told to the model as a desired action.',
           stop='The candidate must preserve every exposed old command exactly. Both training repairs must show actual nonzero '
                'directional authority when evaluated on observed states. For independent command authority require at least one '
                'whole-release-excluded actual repair and at least one separate paid alternative motion to get >=3 material '
                'well-directed clocks (target .08, output .04, cosine >=.50) and RMS <=.90 of zero. A projection that abstains '
                'everywhere or only memorizes own donors does not run new physical games. Report lack of support vs saturation.' )
    if RULE.exists() and _read(RULE)!=p:raise ValueError('Authority rule changed after sealing')
    if not RULE.exists():_write(RULE,p)
    return p


def pick(X,n):
    if not len(X):return X
    s=[0];d=np.sum((X-X[0])**2,axis=-1)
    while len(s)<min(len(X),n) and d.max()>1.e-12:
        t=int(np.argmax(d));s.append(t);d=np.minimum(d,np.sum((X-X[t])**2,axis=-1));
    return X[s]


def basis(X,c):
    z=(X[:,None,:]-c[None,:,:])/WIDTH;d=np.linalg.norm(z,axis=-1);r=np.maximum(0.,1.-d)**4*(1.+4.*d)
    return np.concatenate((r,(r[:,:,None]*z).reshape(len(X),len(c)*X.shape[1])),axis=1)


def bounds(s,r):
    d,lo,hi=map(np.asarray,r);return np.maximum(-.8,(lo-s)/d),np.minimum(.8,(hi-s)/d)


def corrected(original,du,reference,rails):
    du=np.asarray(du).copy();du[np.abs(du)<EPS]=0.;
    low,high=bounds(reference,rails);v=original.copy();g=np.any(du!=0.,axis=-1)
    if du.ndim==1:
        if g:v[:5]=np.clip(v[:5]+du,low[:5],high[:5]);
    elif np.any(g):v[g,:5]=np.clip(v[g,:5]+du[g],low[g,:5],high[g,:5]);
    return v


def common_targets(z):
    q=z['offers'][0]
    return (np.asarray(z['tick'])>=q['from_tick'])&(np.asarray(z['tick'])<q['to_tick'])


def selected(z,only_first=False):
    if not len(z['feature']):return None
    k=common_targets(z) if only_first else np.ones(len(z['feature']),dtype=bool);
    features,ages,expected,seen,reference,tick=[np.asarray(z[s])[k] for s in ('feature','age','observed_stock','issued','reference','tick')];
    return dict(release=z['id'],F=features,t=ages,U=seen,D=(seen-expected)[:,:5],base=expected,R=reference,rails=z['rails'],tick=tick)


def model(examples,known):
    # Same episode weight independent of how many clocks were visible. Do not
    # mix a replay of the current held release into either fit.
    out={v:{} for v in MODES};diag={}
    for j in range(1,5):
        ex=[(z['F'][z['t']==j],z['D'][z['t']==j]) for z in examples if np.any(z['t']==j)];
        if not ex:
            diag[str(j)]=dict(training_rows=0,reason='No actually learned example at this phase')
            continue
        K=np.concatenate([q[0] for q in ex]);U=np.concatenate([q[1] for q in ex]);c=pick(K,CENTERS);B=basis(K,c);
        W=np.concatenate([np.full(len(q[0]),1./len(q[0])) for q in ex]);
        scale=np.maximum(np.sqrt(np.average(B**2,axis=0,weights=W)),.035);B=B/scale;
        keys=np.concatenate([z['F'][z['t']==j] for z in known]);C0=basis(keys,c)/scale;
        nonzero=np.linalg.norm(C0,axis=1)>1.e-14;C=C0[nonzero];
        if len(C):
            _,marks,vh=svd(C,full_matrices=len(C)<C.shape[1]);rank=int(np.sum(marks>marks[0]*SVD_EPS));N=vh[rank:].T
        else:
            rank=0;N=np.eye(B.shape[1])
        resid={};F=np.sqrt(W[:,None])*B;Y=np.sqrt(W[:,None])*U;
        for mode in MODES:
            mm=N if mode=='constrained' else np.eye(B.shape[1]);H=F@mm;
            k=(mm@np.linalg.solve(H.T@H+RIDGE*np.eye(H.shape[1]),H.T@Y))/scale[:,None];
            out[mode][str(j)]=dict(centers=c,weights=k);
            resid[mode]=float(np.max(np.abs(basis(keys,c)@k))) if len(keys) else 0.
        diag[str(j)]=dict(training_rows=len(K),protected_rows=len(keys),protected_in_support=int(np.sum(nonzero)),basis=B.shape[1],
                          rank=rank,free=N.shape[1],max_constraint_residual=resid)
    return out,diag


def live(x,age,weights):
    h=weights.get(str(age));
    if h is None or x is None:return np.zeros(5)
    return (basis(np.asarray(x)[None,:],np.asarray(h['centers']))@np.asarray(h['weights']))[0]


def prediction(z,weights):
    r=np.zeros((len(z['F']),5));
    for j,h in weights.items():
        m=z['t']==int(j)
        if np.any(m):r[m]=basis(z['F'][m],np.asarray(h['centers']))@np.asarray(h['weights']);
    u=corrected(z['base'],r,z['R'],z['rails']);return u,r


def grade(z,weights):
    u,r=prediction(z,weights);d=u[:,:5]-z['base'][:,:5];T=z['D'];m=np.max(abs(T),axis=1)>=.08;v=np.max(abs(d),axis=1)>=.04;
    cosine=np.sum(d*T,axis=1)/np.maximum(1.e-12,np.linalg.norm(d,axis=1)*np.linalg.norm(T,axis=1));
    rms=float(np.sqrt(np.mean((d-T)**2))) if len(T) else 0.;zero=float(np.sqrt(np.mean(T**2))) if len(T) else 0.;
    sign=abs(T)>=.08;well=m&v&(cosine>=.50);good=int(np.sum(well));
    return dict(clocks=len(d),strong_target=int(m.sum()),applied_nonzero=int(v.sum()),useful=good,
        target_rms=zero,estimate_rms_error=rms,relative_error=rms/max(zero,1.e-12),
        sign_n=int(sign.sum()),same_sign=int(np.sum(sign&(np.sign(d)==np.sign(T)))),
        max_action=float(abs(d).max()) if len(d) else 0.,norm_ratio=float(np.linalg.norm(d)/max(1.e-12,np.linalg.norm(T))),
        exact_zero_rows=int(np.sum(np.all(u==z['base'],axis=1))),raw_residual_max=float(np.max(abs(r))) if len(r) else 0.,
        time=z['tick'],desired_delta=T,predicted_delta=d,cosine=cosine,advance=bool(good>=3 and rms<=.90*zero and zero>0.))


def run():
    t=process_time();w=perf_counter();p=capture.seal();seal();raw=_read(capture.DATA);
    if raw['protocol']!=_hash(capture.PLAN):raise ValueError('Changed archived reissue')
    rows={(r['id'],r['role']):r for r in raw['rows']};
    pair=lambda i,which='alternate',short=True:selected(rows[i,which],short);
    positives=[pair(i) for i in capture.DONORS];protected=[pair(i,'base',False) for i in (*capture.HARMS,*capture.PROTECT)];
    full,diag=model(positives,protected);comparisons={}
    for j,m in full.items():
        c={};c['known_training']={i:grade(pair(i),m) for i in capture.DONORS};
        c['paid_protected']={i:grade(pair(i,'base',False),m) for i in (*capture.HARMS,*capture.PROTECT)};
        c['new_paid_states']={i:grade(pair(i,'base',False),m) for i in capture.OTHER_PAID};
        c['new_paid_motions']={i:grade(pair(i),m) for i in capture.OTHER_MOTIONS};
        c['actual_harms']={i:grade(pair(i),m) for i in capture.HARMS};c['leave_release_out']={}
        comparisons[j]=c
    for i in capture.DONORS:
        f,d=model([z for z in positives if z['release']!=i],protected);
        for mode in MODES:
            comparisons[mode]['leave_release_out'][i]=grade(pair(i),f[mode]);
    J=comparisons['constrained'];retained=all(x['exact_zero_rows']==x['clocks'] for x in J['paid_protected'].values());
    on_source=all(x['advance'] for x in J['known_training'].values());held=any(x['advance'] for x in J['leave_release_out'].values());
    novel=any(x['advance'] for x in J['new_paid_motions'].values());
    advance=retained and on_source and held and novel
    times=dict(reissue_cpu=sum(z['cpu'] for z in rows.values()),reissue_wall_worker_sum=sum(z['wall'] for z in rows.values()),
               fit_cpu=process_time()-t,fit_wall=perf_counter()-w)
    state=capture.servo.util.normalize(dict(protocol=_hash(RULE),tapes=_hash(capture.DATA),comparisons=comparisons,
        phase_capacity=diag,prior_physical_scores=[dict(id=q['id'],scope=q['scope'],scores=q.get('previous_complete_scores'),same=q.get('shared')) for q in p['cases']],
        retained=retained,source_authority=on_source,held_repair_authority=held,independent_other_motion_authority=novel,advance=advance,timing=times));
    _write(OUT,state)
    if advance:_write(MODEL,capture.servo.util.normalize(dict(protocol=_hash(RULE),weights=full['constrained'])));
    print('TT512 authority',retained,on_source,held,novel,advance,times,flush=True);return state


if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('stage',choices=('seal','fit'));q=p.parse_args();
    if q.stage=='seal':seal()
    else:run()
