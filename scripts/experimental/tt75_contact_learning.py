"""Learn normal table-contact evolution using delayed RGB positions only.

No native state/reward array is loaded. This preliminary system-identification
test compares continuous force with a learned instantaneous reversal on the
same release-disjoint optical forecast tasks. It is not yet a deployed filter.
"""
import argparse
import json
from pathlib import Path
from time import monotonic,process_time
from hashlib import sha256

import numpy as np

SOURCE=Path('artifacts/tt37/hz60-practice.npz')
ROOT=Path('artifacts/tt75/contact-learning')
STEP=1/960
NODE,WEIGHT=np.polynomial.legendre.leggauss(5)
NODE=(NODE+1)/2;WEIGHT=WEIGHT/2


def packets(path):
    with np.load(path) as archive:
        # Explicit public allowlist: never load evaluation/native-label arrays.
        sensor=archive['sensor'][:,:4].copy();groups=archive['groups'].copy()
        period=float(archive['period'])
        sigma=float(archive['position_sigma_z']) if 'position_sigma_z' in archive else .0012
    # Preserve the original physical windows when changing camera rate.
    pre_count=max(6,round(.1/period));gap=max(2,round((2/60)/period))
    future_count=max(6,round(.1/period));post_count=pre_count
    margin=gap+pre_count-1
    rows=[]
    for i in range(margin,len(sensor)-margin):
        window=sensor[i-margin:i+margin+1]
        if not np.isfinite(window).all() or not np.all(groups[i-margin:i+margin+1]==groups[i]):continue
        if not np.allclose(np.diff(window[:,0]),period,atol=1.e-8):continue
        z=sensor[:,3]
        if z[i]>.87 or z[i]>=min(z[i-1],z[i+1]):continue
        pre=sensor[i-gap-pre_count+1:i-gap+1];post=sensor[i+gap:i+gap+post_count]
        tp=pre[:,0]-pre[-1,0];tq=post[:,0]-post.mean(0)[0]
        velocity=(tp-tp.mean())@pre[:,1:4]/((tp-tp.mean())@(tp-tp.mean()))
        outgoing=tq@post[:,1:4]/(tq@tq)
        if velocity[2]>-.8 or outgoing[2]<.8 or velocity[1]*outgoing[1]<=.5:continue
        design=np.column_stack((np.ones(len(tp)),tp,.5*tp*tp))
        prior=-9.81-.13*np.linalg.norm(velocity)*velocity[2]
        normal=design.T@design/sigma**2;target=design.T@pre[:,3]/sigma**2
        normal[2,2]+=1/4**2;target[2]+=prior/4**2
        state=np.linalg.solve(normal,target)
        horizontal=float(velocity[:2]@velocity[:2])
        # Fit the free-acceleration offset after removing the integrated
        # velocity-dependent drag. In particular, do not carry descending
        # drag acceleration unchanged into the rising trajectory.
        total=state.copy()
        for _ in range(2):
            speed=total[1]+total[2]*tp[:,None]*NODE
            drag=-.13*np.sqrt(horizontal+speed*speed)*speed
            displacement=tp*tp*np.sum(WEIGHT*(1-NODE)*drag,axis=1)
            adjusted=design.T@(pre[:,3]-displacement)/sigma**2
            adjusted[2]+=-9.81/4**2
            state=np.linalg.solve(normal,adjusted)
            total=np.r_[state[:2],state[2]-.13*np.sqrt(horizontal+state[1]**2)*state[1]]
        future=sensor[i-gap+1:i-gap+1+future_count]
        rows.append(dict(release=int(groups[i,0]),direction=int(np.sign(velocity[1])),
            state=state.tolist(),times=(future[:,0]-pre[-1,0]).tolist(),target=future[:,3].tolist(),
            minimum=float(z[i]),horizontal_speed_squared=horizontal,index=i))
    if len(rows)<30 or len({r['release'] for r in rows})<8:
        raise ValueError('Insufficient independent public bounce trajectories')
    return rows,period


def forecast(parameters,cases,kind):
    theta=np.asarray([r['state'] for r in cases]);n=len(parameters)
    z=np.broadcast_to(theta[:,0],(n,len(cases))).copy();v=np.broadcast_to(theta[:,1],z.shape).copy()
    offset=theta[:,2][None,:];horizontal=np.asarray([r['horizontal_speed_squared'] for r in cases])[None,:]
    h=parameters[:,0,None];hit=np.zeros_like(z,dtype=bool)
    def free(speed):return offset-.13*np.sqrt(horizontal+speed*speed)*speed
    samples=np.rint(np.asarray(cases[0]['times'])/STEP).astype(int)
    if not all(np.allclose(r['times'],samples*STEP,atol=1.e-8) for r in cases):
        raise ValueError('Different public sampling intervals')
    predictions=[]
    if kind=='continuous':
        k=np.exp(parameters[:,1,None]);c=np.exp(parameters[:,2,None])
        def force(position,speed):return np.where(position<h,np.maximum(0.,k*(h-position)-c*speed),0.)
    for tick in range(1,int(samples[-1])+1):
        if kind=='continuous':
            az=free(v)+force(z,v);zm=z+.5*STEP*v;vm=v+.5*STEP*az
            z=z+STEP*vm;v=v+STEP*(free(vm)+force(zm,vm))
        else:
            a=free(v);vm=v+.5*STEP*a;zn=z+STEP*vm;vn=v+STEP*free(vm)
            contact=(~hit)&(zn<h)&(v<0)
            fraction=np.clip((z-h)/np.maximum(z-zn,1.e-12),0.,1.)
            delay=STEP*fraction;left=STEP-delay
            hit_velocity=v+delay*free(v+.5*delay*a)
            reflected=-parameters[:,1,None]*hit_velocity
            middle=reflected+.5*left*free(reflected)
            z=np.where(contact,h+left*middle,zn)
            v=np.where(contact,reflected+left*free(middle),vn);hit|=contact
        if tick in samples:predictions.append(z.copy())
    return np.stack(predictions,axis=-1)


def fit(cases,kind,seed):
    center=float(np.median([r['minimum'] for r in cases]));rng=np.random.default_rng(seed)
    bounds=np.array([[center-.02,center+.04],
        *([[np.log(1.e4),np.log(2.e6)],[np.log(.1),np.log(600.)]] if kind=='continuous' else [[.45,1.05]])])
    mean=bounds.mean(1);std=(bounds[:,1]-bounds[:,0])/2;best=None
    labels=np.asarray([r['target'] for r in cases])
    history=[]
    for generation in range(6):
        candidates=np.clip(rng.normal(mean,std,(64,len(mean))),bounds[:,0],bounds[:,1])
        candidates[0]=mean
        if best is not None:candidates[1]=best[1]
        residual=forecast(candidates,cases,kind)-labels
        # Robust public-image forecast loss, all trajectories retained.
        error=np.abs(residual);loss=np.mean(np.where(error<.004,.5*error**2,.004*(error-.002)),axis=(1,2))
        order=np.argsort(loss);elite=candidates[order[:8]]
        if best is None or loss[order[0]]<best[0]:best=(float(loss[order[0]]),candidates[order[0]].copy())
        mean=elite.mean(0);std=np.maximum(elite.std(0),(bounds[:,1]-bounds[:,0])*.012)
        history.append(best[0])
    return best[1],history


def run(source,out):
    if out.exists():raise ValueError('Use a new complete optical-learning receipt')
    clock,cpu=monotonic(),process_time();cases,period=packets(source)
    with np.load(source) as archive:
        observation_sigma=float(archive['position_sigma_z']) if 'position_sigma_z' in archive else .0012
    groups=np.random.default_rng(75011).permutation(sorted({r['release'] for r in cases}))
    folds=np.array_split(groups,5);rows=[]
    for fold,test in enumerate(folds):
        calibration=folds[(fold+1)%5]
        training=[r for r in cases if r['release'] not in {*test,*calibration}]
        cal=[r for r in cases if r['release'] in calibration];held=[r for r in cases if r['release'] in test]
        for kind in ('instantaneous','continuous'):
            parameters,history=fit(training,kind,75001+fold)
            calibration_error=forecast(parameters[None,:],cal,kind)[0]-np.asarray([r['target'] for r in cal])
            band=np.maximum(observation_sigma,np.quantile(abs(calibration_error),.9,axis=0))
            error=forecast(parameters[None,:],held,kind)[0]-np.asarray([r['target'] for r in held])
            rows.append(dict(fold=fold,kind=kind,training_releases=sorted({r['release'] for r in training}),
                calibration_releases=calibration.tolist(),test_releases=test.tolist(),
                train_cases=len(training),calibration_cases=len(cal),held_cases=len(held),
                parameters=parameters.tolist(),train_loss=history,band90_m=band.tolist(),
                held_errors_m=error.tolist(),held_releases=[r['release'] for r in held],
                held_direction=[r['direction'] for r in held]))
            print(fold,kind,'MAE_mm',1000*abs(error).mean(),'band90coverage',np.mean(abs(error)<=band),flush=True)
    result=dict(schema='tt75_public_contact_system_identification_v2',source=str(source),
        source_sha256=sha256(source.read_bytes()).hexdigest(),model_source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
        source_columns='sensor[:,0:4], groups, period only; no native/evaluation arrays',
        free_dynamics='Observed pre-arc fitted acceleration offset plus velocity-dependent drag; same free dynamics in both contact families.',
        cases=len(cases),releases=len(groups),period=period,incoming=sum(r['direction']<0 for r in cases),
        outgoing=sum(r['direction']>0 for r in cases),rows=rows,wall_seconds=monotonic()-clock,cpu_seconds=process_time()-cpu,
        native_control_ticks=0,scope='Five release-disjoint train/calibration/test partitions. Both models learn from identical future RGB positions; normal-force evolution is the only changed family. Future optical minimum selects training/evaluation windows only; it is not a deployable causal start detector. A runtime posterior observer and actual fresh game qualification are still required.')
    out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(result,separators=(',',':'))+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,default=SOURCE)
    p.add_argument('--out',type=Path,default=ROOT/'public60.json')
    a=p.parse_args();run(a.source,a.out)
