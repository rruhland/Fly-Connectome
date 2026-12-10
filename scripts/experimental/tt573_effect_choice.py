"""One fitted public-cue choice, then separate held physical capacity measurement."""
import argparse
from pathlib import Path
from time import process_time,perf_counter
from unittest.mock import patch
import os

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

from . import tt573_motor_practice as T,tt571_consolidation as credit
from .tt4_transfer_trial import _read,_write,_hash
from .tt19_view_full_game import digest_json

ROOT=T.ROOT;MODEL=ROOT/'effect-choice.json';PLAN=ROOT/'held-protocol.json'
A=T.A


def bounds():
    return tuple(np.asarray(z)for z in _read(A.receipts.rails.CALIBRATION)['rows'][0]['record']['calibration'])


def feature(cut,k):
    x,q,ref,u,prev=[np.asarray(cut[a])for a in ('x','q','ref','u','prev')]
    stride,lo,hi=bounds();old=_read(A.skill.MODEL)
    D=np.column_stack([A.skill.direct(old[a],x,q,ref,stride,lo,hi,u,prev)[:5]-u[:5]
                       for a in ('paired','absolute')])
    U,sv,_=np.linalg.svd(D,full_matrices=True);rank=int(sum(sv>1e-5));P=np.eye(5)-U[:,:rank]@U[:,:rank].T
    mapper,dyn=T.geometry.body.body();center,n,Jp,Jn=T.geometry.geometry(mapper,q)
    if n@(-x[3:6])<0:n=-n;Jn=-Jn
    up=np.array([0.,0.,1.])-n*n[2];up/=max(.10,np.linalg.norm(up))
    G=np.vstack((Jp[1]/.25,Jp[2]/.25,up@Jn,Jp[0]/.25))@dyn;H=G@P;theta=T.INTENTS[k]
    d=P@H.T@np.linalg.solve(H@H.T+.12*np.eye(4),theta);d*=T.BUDGET/max(1e-8,np.linalg.norm(d))
    gap=float(n@(x[:3]-center))
    strength=float(T.geometry.smooth((.95-gap)/.35)*T.geometry.smooth((gap+.08)/.18))
    issued=A.receipts.rails.limit_signed(u[:5]+d*strength,ref[:5],stride[:5],lo[:5],hi[:5]);actual=issued-u[:5]
    f=np.r_[cut['feature'],theta,np.abs(theta),actual,G@actual]
    return f,dict(old_rank=rank,old_singular_values=sv.tolist(),first_delta=actual.tolist(),
                  projected_delta=d.tolist(),gap=gap,strength=strength)


def forest(X,y):
    m=ExtraTreesRegressor(n_estimators=256,max_depth=7,min_samples_leaf=3,
        random_state=T.SEED,n_jobs=1,max_features=1.0)
    return m.fit(X,y)


def pack(m):
    return [dict(feature=t.tree_.feature.tolist(),threshold=t.tree_.threshold.tolist(),
        left=t.tree_.children_left.tolist(),right=t.tree_.children_right.tolist(),
        value=t.tree_.value[:,0,0].tolist())for t in m.estimators_]


def predict(trees,X):
    # sklearn trees compare float32 inputs; retain precisely that conversion.
    X=np.asarray(X,dtype=np.float32);out=[]
    for x in X:
        v=[]
        for t in trees:
            j=0
            while t['left'][j]>=0:
                j=t['left'][j]if x[t['feature'][j]]<=t['threshold'][j]else t['right'][j]
            v.append(t['value'][j])
        out.append(float(np.mean(v)))
    return np.asarray(out)


def choice(trees,cut):
    F=np.asarray([feature(cut,k)[0]for k in range(len(T.NAMES))]);v=predict(trees,F);v[0]=0.
    return int(np.argmax(v)),v.tolist()


def fit():
    if PLAN.exists():return check()
    p=T.check();X=[];y=[];groups=[];facts=[]
    for c in p['practice']:
        base=_read(T.path(c,0))
        for k in range(len(T.NAMES)):
            q=_read(T.path(c,k));score=credit.grade(base,q)
            if score is None:raise ValueError('Every matched practice option requires completed actual reward')
            f,public=feature(q['cut'],k);X.append(f);y.append(score);groups.append(c['index'])
            facts.append(dict(case=c['id'],option=k,value=score,public=public,source=str(T.path(c,k))))
    X=np.asarray(X);y=np.asarray(y);groups=np.asarray(groups);loo=[]
    for c in p['practice']:
        keep=groups!=c['index'];m=forest(X[keep],y[keep]);idx=np.flatnonzero(~keep)
        v=m.predict(X[idx]);v[0]=0.;k=int(np.argmax(v));z=_read(T.path(c,k))
        loo.append(dict(id=c['id'],width=c['width'],lesson=c['lesson'],choice=k,name=T.NAMES[k],
            predicted=v.tolist(),actual_advantage=float(y[idx[k]]),target=z['target']))
    m=forest(X,y);trees=pack(m)
    error=float(np.max(abs(m.predict(X)-predict(trees,X))))
    if error>1e-12:raise ValueError('JSON readout differs from original fitted forest')
    data=dict(schema='tt573-real-reward-paired-option-advantage-forest-v1',trees=trees,facts=facts,
        leave_whole_release_out=loo,json_parity_max_error=error,training_releases=[c['id']for c in p['practice']],
        method='Fixed256ExtraTrees depth7,minleaf3,seed5731901. All13options on every10trainingrelease; '
            'paired actual legal delta, or .4following delta when both already legal and actual next offers exist. '
            'Current public27axis feature plus4requested calibrated intent,4absolute intent,5first feasible '
            'signed correction,4calibrated local effects. No later flight, actual state change, width, release, '
            'target or native diagnostic is a predictor. Exact zero option value0. Largest positive learned '
            'gain, otherwisezero. One fixed readout, no threshold, gain, learner or held result sweep.')
    _write(MODEL,data)
    assigned=[]
    for c in p['held']:
        base=_read(A.fpath(dict(c,index=c['tt571_index']),'zero'));k,v=choice(trees,base['cut'])
        assigned.append(dict(case=c,choice=k,name=T.NAMES[k],scores=v,cut=base['cut']))
    files=[Path(__file__),T.PLAN,Path(T.__file__),MODEL,A.PLAN,Path(credit.__file__),
        *[T.path(c,k)for c in p['practice']for k in range(len(T.NAMES))]]
    out=dict(schema='tt573-frozen-choice-first-held-authority-second-v1',held=assigned,
        pins={str(f):_hash(f)for f in files},
        protocol='First run the one frozen choice on all5 held ordinary all-three-law failures and4other paid '
            'controls. Repeat exact zero and public/body prefix. Never fit on these releases. Then run remaining '
            'fixed13options only on5held failures to measure separate physical authority. No choice may be '
            'revised using those outcomes. Controls get selected andzero only. No full-game claim.',
        bounds='5x13+4x2 at most73actual suffixes plus3duplicatezero proofs,300controls each. '
            'All original public30Hzoptics, actualTT478 replies and directTT553following command law. '
            'Same future request and current incoming verified. Report learned chosen outcome and family '
            'any-option capacity separately, own-current vs next stock return separately.')
    _write(PLAN,out);return out


def check():
    p=_read(PLAN)
    for f,h in p['pins'].items():
        if _hash(Path(f))!=h:raise ValueError(f'TT573 fixed choice changed: {f}')
    return p


def dest(c,k):return ROOT/f"held-{c['index']:02}-{k:02}.json.gz"


def play(core,part,parts):
    p=check();os.sched_setaffinity(0,{core});old=_read(A.skill.MODEL);m=_read(MODEL)
    cpu,wall=process_time(),perf_counter();A.S.C.worker([core]);verified=False
    for d in p['held']:
        c=d['case'];chosen=d['choice']
        if c['index']%parts!=part:continue
        options=list(dict.fromkeys([chosen,0,*range(13)]if c['lesson']=='uncovered_fault'else[chosen,0]))
        if all(dest(c,k).exists()for k in options):continue
        with patch.object(A.S.M.C.core,'draw',A.DRAW),A.S.C.NEAR.local.partner.enabled([]):
            s=A.snapshot(c)
            if s is None or s['cut']!=d['cut']:raise ValueError('Held original public state differs')
            k0,v=choice(m['trees'],s['cut'])
            if k0!=chosen or v!=d['scores']:raise ValueError('Frozen causal choice differs')
            _write(ROOT/f"held-prefix-{c['index']:02}.json",dict(case=c,cut=s['cut'],prefix_cpu_s=s['prefix_s'],
                choice=chosen,scores=v,protocol=_hash(PLAN)))
            for k in options:
                f=dest(c,k)
                if f.exists():continue
                if k==0:z=A.branch(c,'zero',None,{},s);trace=[]
                else:
                    motor=T.Motor(s,T.INTENTS[k],old)
                    with patch.object(A.skill,'direct',motor):z=A.branch(c,'paired',None,{'paired':None},s)
                    trace=motor.trace
                    if trace and not np.array_equal(np.asarray(trace[0]['actual_delta']),feature(s['cut'],k)[1]['first_delta']):
                        raise ValueError('Native actual first motor differs from fitted public option feature')
                z.update(protocol=_hash(PLAN),case=c['id'],intent_index=k,intent_name=T.NAMES[k],
                    intent=T.INTENTS[k].tolist(),primitive_trace=trace,learner_selected=k==chosen)
                if k==0:
                    baseline=_read(A.fpath(dict(c,index=c['tt571_index']),'zero'))
                    fields=('actual_suffix','events','placements','target','public_suffix')
                    same={key:digest_json(z[key])==digest_json(baseline[key])for key in fields}
                    if not all(same.values()):raise ValueError(f'Held original zero differs:{same}')
                    z['old_zero_parity']=same
                    if not verified:
                        replay=A.branch(c,'zero',None,{},s)
                        same={key:digest_json(z[key])==digest_json(replay[key])for key in fields}
                        if not all(same.values()):raise ValueError('Held restored suffix is not exact')
                        _write(ROOT/f'held-restore-proof-{part}.json',dict(case=c['id'],match=same,
                            controls=len(replay['actual_suffix']),cpu_s=replay['cpu_s'],protocol=_hash(PLAN)))
                        verified=True
                _write(f,z)
                print('TT573 HELD',c['index'],c['id'],c['lesson'],T.NAMES[k],'CHOSEN'if k==chosen else'capacity',
                    z['scorable'],z.get('target'),flush=True)
    _write(ROOT/f'held-clock-{part}.json',dict(cpu_s=process_time()-cpu,wall_s=perf_counter()-wall,core=core))


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('task',choices=('fit','play'))
    a.add_argument('--core',type=int,default=1);a.add_argument('--part',type=int,default=0);a.add_argument('--parts',type=int,default=3)
    q=a.parse_args()
    if q.task=='fit':
        p=fit();print(_hash(PLAN),[(x['case']['id'],x['name'])for x in p['held']],flush=True)
    else:play(q.core,q.part,q.parts)
