"""Learn new continuous five-axis motor fields from actual optical/reward effects."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from pathlib import Path
from time import process_time,perf_counter
from unittest.mock import patch
import os

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp

from . import tt587_motor_discovery as old,tt573_whole_games as whole
from .tt4_transfer_trial import _read,_write,_hash
from .tt19_view_full_game import digest_json

ROOT=Path('artifacts/tt596_optical_motor_search');FIT=ROOT/'fit.json';PLAN=ROOT/'protocol.json'
SEED=5961911;EPS=.50;RIDGE=.08;LIMIT=.68
A=old.history.A


def context(cut):return old.memory.public_state(cut)


def bound(theta):
    x=np.asarray(theta,dtype=float).reshape(2,5)
    return x*np.minimum(1.,LIMIT/np.maximum(np.linalg.norm(x,axis=1),1.e-12))[:,None]


def reward(row,center,precision):
    t=row['target'];quality=old.public_quality(row,center,precision)
    return (2.*float(t['legal'])+.25*float(t['powered'])+.25*float(t['next_legal']is True)+.35*quality),quality


def training():
    p=old.seal();camera=_read(old.optical.ROOT/'held-camera.json')
    center=np.asarray(camera['center']);precision=np.linalg.inv(camera['covariance'])
    cases={c['id']:c for c in p['develop']+p['held']};rows={};rejected=[];files={}
    def add(f,law,r):
        files[str(f)]=_hash(f);t=r.get('target')
        if not r.get('scorable')or not t:
            rejected.append(dict(source=str(f),reason='not exact scorable incoming'));return
        identity=next((c for c in cases.values()if c['arrival']==t['incoming']),None)
        if identity is None:rejected.append(dict(source=str(f),reason='incoming differs from original'));return
        key=(identity['parent_id'],digest_json(law))
        y,q=reward(r,center,precision)
        item=dict(id=identity['id'],parent=identity['parent_id'],cue=context(r['cut']).tolist(),law=law,
            reward=y,quality=q,legal=t['legal'],answered=t['powered'],following=t['next_legal'],
            source=str(f),source_sha256=_hash(f),actual_controls=len(r['actual_suffix']),anchor=False)
        if key in rows:
            prior=rows[key]
            if any(prior[k]!=item[k]for k in ('cue','legal','answered','following')):raise ValueError('Duplicate actual motor law has inconsistent evidence')
        else:rows[key]=item
    for pattern in ('practice-*.json.gz','held-*.json.gz'):
        for f in sorted(old.ROOT.glob(pattern)):
            z=_read(f);add(f,z['law'],z['trial'])
    miss=_read(old.ROOT/'miss-credit/protocol.json')
    for f in sorted((old.ROOT/'miss-credit').glob('??-??.json.gz')):
        z=_read(f);add(f,miss['laws'][z['sample']],z['trial'])
    # A real baseline-issued successful field is exactly theta=0. These are
    # previously attained, rewarded public states, not dummy feature rows.
    for c in old.history.check()['practice']:
        f=old.history.dest(c,0);r=_read(f)
        if not r.get('scorable')or not r['target']['legal']:continue
        y,q=reward(r,center,precision);key=(c['parent_id'],'paid-zero')
        rows[key]=dict(id=c['id'],parent=c['parent_id'],cue=context(r['cut']).tolist(),law=np.zeros((2,5)).tolist(),
            reward=y,quality=q,legal=True,answered=r['target']['powered'],following=r['target']['next_legal'],
            source=str(f),source_sha256=_hash(f),actual_controls=len(r['actual_suffix']),anchor=True)
        files[str(f)]=_hash(f)
    return list(rows.values()),rejected,files


def fit():
    if FIT.exists():return _read(FIT)
    ROOT.mkdir(exist_ok=True);cpu,wall=process_time(),perf_counter();rows,rejected,files=training()
    groups=defaultdict(list)
    for j,r in enumerate(rows):groups[r['parent']].append(j)
    ids=list(groups);G=len(ids);X=np.asarray([rows[groups[k][0]]['cue']for k in ids])
    if any(any(rows[j]['cue']!=X[i].tolist()for j in groups[k])for i,k in enumerate(ids)):
        raise ValueError('One empirical context has different actual public cuts')
    floors=np.r_[[.06,.06,.06,.25,.25,.25],np.full(5,.04),np.full(5,.025),np.full(5,.01)]
    scale=np.maximum(np.quantile(X,.75,axis=0)-np.quantile(X,.25,axis=0),floors)
    Z=(X-np.median(X,axis=0))/scale
    distance=np.mean((Z[:,None]-Z[None])**2,axis=2)
    positive=np.where(distance>1.e-12,distance,np.inf)
    bandwidth=float(np.median(np.min(positive,axis=1)))
    if not np.isfinite(bandwidth)or bandwidth<=0:raise ValueError('No distinct public contexts')
    R=np.array([r['reward']for r in rows]);L=np.array([r['law']for r in rows]).reshape(-1,10)
    active=[j for j in groups.values()if len(j)>1]
    def dual(eta):
        return eta*EPS+sum(eta*(logsumexp(R[j]/eta)-np.log(len(j)))for j in active)/len(active)
    solution=minimize_scalar(dual,bounds=(.001,8.),method='bounded',options={'xatol':1.e-9})
    if not solution.success:raise ValueError('Relative entropy dual did not converge')
    eta=float(solution.x);weights=np.zeros(len(rows));means=[];kl=0.;active_kl=0.
    for indexes in groups.values():
        e=R[indexes]/eta;w=np.exp(e-logsumexp(e));weights[indexes]=w/G
        divergence=float(w@(np.log(np.maximum(w,1.e-300))+np.log(len(indexes))))
        kl+=divergence/G
        if len(indexes)>1:active_kl+=divergence/len(active)
        means.append(w@L[indexes])
    kernel=np.exp(-distance/(2*bandwidth));means=np.asarray(means)
    beta=np.linalg.solve(kernel+RIDGE*np.eye(G),means);predicted=kernel@beta
    group_index={key:i for i,key in enumerate(ids)}
    residual=np.array([L[j]-predicted[group_index[r['parent']]]for j,r in enumerate(rows)])
    covariance=(residual*weights[:,None]).T@residual+.025**2*np.eye(10)
    z=dict(schema='tt596-finite-context-reps-new-continuous-gaussian',rows=rows,rejected=rejected,
        centers=X.tolist(),scale=scale.tolist(),bandwidth=bandwidth,beta=beta.tolist(),covariance=covariance.tolist(),
        eta=eta,empirical_kl=kl,active_exploration_kl=active_kl,epsilon=EPS,weights=weights.tolist(),group_target_means=means.tolist(),
        source_parents=ids,n=len(rows),paid_rows=sum(r['legal']for r in rows),zero_anchors=sum(r['anchor']for r in rows),
        pins={**files,str(old.PLAN):_hash(old.PLAN),str(old.history.PLAN):_hash(old.history.PLAN),
            str(old.optical.ROOT/'held-camera.json'):_hash(old.optical.ROOT/'held-camera.json'),str(Path(__file__)):_hash(Path(__file__))},
        cpu_s=process_time()-cpu,wall_s=perf_counter()-wall,
        method='Equal prior mass for each actual parent context. Conditional empirical REPS solves one temperature under average exploratory-context KL<=.50; '
            'within-context rewards include failures and their observed optical departure. Context mass cannot migrate to lucky parents. '
            'A fixed public-kernel ridge emits new continuous motor means; covariance uses actual action residuals. '
            'Paid zero anchors are actual TT553-earned states, not constructed zero-reference observations.',
        outside=dict(url='https://raw.githubusercontent.com/rock-learning/bolero/master/bolero/optimizer/creps.py',
            checked='2026-12-11',scope='Independent finite-context specialization of relative-entropy policy search; not an exact copy of bolero continuous-context implementation.'))
    _write(FIT,z);print('TT596 fit',len(rows),G,'paid/anchors',z['paid_rows'],z['zero_anchors'],'KL',kl,flush=True);return z


def distribution(model,cue):
    centers=np.asarray(model['centers']);delta=(centers-np.asarray(cue))/np.asarray(model['scale'])
    k=np.exp(-np.mean(delta*delta,axis=1)/(2*model['bandwidth']))
    return bound(k@np.asarray(model['beta'])),np.asarray(model['covariance'])


def seal():
    if PLAN.exists():return check()
    m=fit();sources=[]
    for i in range(24):
        f=whole.dest('fresh',i,'tt553')
        sources.extend(old.history.records(f,'tt553'))
    deny=set(m['source_parents']);chosen=[];used=set(deny)
    for width in A.WIDTHS:
        for kind,n in (('fault',4),('paid',2)):
            pool=[c for c in sources if c['width']==width and(c['archived']=='paid')==(kind=='paid')
                and c['parent_id']not in used and(kind!='paid'or c['archived_powered']and c['archived_next'])]
            pool.sort(key=lambda c:digest_json([SEED,width,kind,c['parent_id'],c['id'],c['leg']]))
            count=0
            for c in pool:
                if c['parent_id']in used:continue
                chosen.append(dict(c,kind=kind));used.add(c['parent_id']);count+=1
                if count==n:break
            if count!=n:raise ValueError(f'Insufficient disjoint ordinary {width}/{kind} parents:{count}/{n}')
    chosen.sort(key=lambda c:digest_json([SEED,'order',c['parent_id']]))
    for i,c in enumerate(chosen):c['index']=i
    files=[Path(__file__),FIT,whole.PLAN,Path(old.__file__),Path(A.__file__),Path(A.roi.__file__),
        Path(A.S.C.NEAR.local.partner.__file__),*[Path(c['origin'])for c in chosen]]
    p=dict(schema='tt596-new-fields-vs-matched-dose-blind-native-v1',cases=chosen,seed=SEED,pins={str(f):_hash(f)for f in files},
        prior='All exact actual TT587 practice/old-held/miss-credit fields, deduplicated by parent and coefficients. '
            'Invalid incoming trials excluded. Additional actual paid TT573 zero branches anchor unchanged behavior. '
            'These earlier consumed studies are training now; no training parent enters the prospective new12.',
        treatment='Per root exactly one conditional mean and three new Gaussian samples. Mean not normalized up; samples '
            'bounded by original .68 per phase. Four independent random orientations match those exact two per-phase norms. '
            'No labels/outcomes from this panel update the frozen model or select a vector. Deployable mean is scored separately from four-attempt practice portfolio.',
        physical='Actual same incoming and full public/body/reference cut; verified zero baseline suffix. '
            'Original30Hz optics/60Hz joint and TT478, exact TT546ROI/TT510. No near simulator or future plan. '
            'Current public depth/velocity and true servo rails continuously shape the two-phase direct5-axis rates. '
            'Native snapshot is practice-only. Every attempted outcome and mismatch remains assigned; no resampling.',
        criterion='Open no whole-game exam unless deterministic mean itself newly pays and is physically answered on>=2of8 faults, '
            'keeps4of4 actually paid controls, and at least one rescued ball earns the following real arm return. '
            'Report warm/blind portfolio authority separately. Stop failed mean without gain, kernel or dose sweep.',
        budget='12 zero controls plus96 intervention suffixes, one core0 nice5. Expected<=600processCPUseconds including paid prefix reconstruction. '
            'Native per-branch300camera limit is censored if not settled, never assumed failure or success.')
    _write(PLAN,p);print('TT596 sealed',_hash(PLAN),[(c['id'],c['kind'],c['width'])for c in chosen],flush=True);return p


def check():
    p=_read(PLAN)
    for f,h in p['pins'].items():
        if _hash(Path(f))!=h:raise ValueError(f'TT596 endpoint changed:{f}')
    return p


def proposals(model,cut,index):
    mean,cov=distribution(model,context(cut));rng=np.random.default_rng([SEED,index,59627])
    warm=[mean]+[bound(rng.multivariate_normal(mean.ravel(),cov))for _ in range(3)]
    blind=[]
    for x in warm:
        b=rng.normal(size=(2,5));b*=np.linalg.norm(x,axis=1)[:,None]/np.linalg.norm(b,axis=1)[:,None];blind.append(b)
    return dict(mean=mean.tolist(),warm=[x.tolist()for x in warm],blind=[x.tolist()for x in blind])


def path(i,role,j=0):return ROOT/f'trial-{i:02d}-{role}-{j:02d}.json.gz'


class RecordedFeedback(old.Feedback):
    def __init__(self,theta):super().__init__(theta);self.trace=[]
    def __call__(self,unused,x,q,ref,stride,lo,hi,u,previous):
        issued=super().__call__(unused,x,q,ref,stride,lo,hi,u,previous)
        self.trace.append(dict(call=len(self.trace),x=None if x is None else x.tolist(),q=q.tolist(),ref=ref.tolist(),
            previous_q=previous.tolist(),base=u.tolist(),issued=issued.tolist(),delta=(issued-u).tolist()))
        return issued


def play(core):
    p=check();m=_read(FIT);os.sched_setaffinity(0,{core});cpu,wall=process_time(),perf_counter();A.S.C.worker([core])
    for c in p['cases']:
        with patch.object(A.S.M.C.core,'draw',A.DRAW),A.S.C.NEAR.local.partner.enabled([]):
            snapshot=A.snapshot(c);base=A.branch(c,'zero',None,{},snapshot)
            if snapshot is None or not base['scorable']:
                _write(ROOT/f'invalid-{c["index"]:02d}.json',dict(protocol=_hash(PLAN),case=c,zero=base));continue
            archived=_read(Path(c['origin']))['points'][c['point']];cut=base['cut']['t'];n=len(base['actual_suffix'])
            if base['actual_suffix']!=archived['actions'][cut:cut+n]:raise ValueError('Zero actuator suffix differs from ordinary parent')
            if base['events']!=archived['events'][:len(base['events'])]:raise ValueError('Zero native event prefix differs from ordinary parent')
            options=proposals(m,base['cut'],c['index']);_write(path(c['index'],'zero'),dict(protocol=_hash(PLAN),case=c,trial=base,options=options,prefix_cpu_s=snapshot['prefix_s']))
            for j in range(4):
                order=('warm','blind')if(c['index']+j)%2==0 else('blind','warm')
                for role in order:
                    f=path(c['index'],role,j)
                    if f.exists():continue
                    theta=options[role][j]
                    motor=RecordedFeedback(theta)
                    with patch.object(A.skill,'direct',motor):
                        trial=A.branch(c,'paired',None,{'paired':None},snapshot)
                    if [r['issued']for r in motor.trace]!=trial['actual_suffix'][:len(motor.trace)]:raise ValueError('Recorded proposed law is not issued')
                    exact=bool(trial.get('target')and trial['scorable']and trial['target']['incoming']==base['target']['incoming']and trial['cut']==base['cut'])
                    novel=min(np.linalg.norm(np.asarray(r['law'])-theta)for r in m['rows'])
                    _write(f,dict(protocol=_hash(PLAN),case=c['id'],role=role,index=c['index'],sample=j,
                        theta=theta,trial=trial,exact=exact,distance_to_prior_law=float(novel),
                        command_trace=motor.trace,
                        material_clocks=sum(v['change']>=.025 for v in trial.get('public_suffix',[]))))
                    print('TT596',c['index'],c['id'],c['kind'],role,j,'exact',exact,
                        None if not trial.get('target')else(trial['target']['legal'],trial['target']['powered'],trial['target']['next_legal']),flush=True)
    _write(ROOT/'native-clock.json',dict(cpu_s=process_time()-cpu,wall_s=perf_counter()-wall,core=core))


def report():
    p=check();rows=[];complete=True
    for c in p['cases']:
        f=path(c['index'],'zero')
        if not f.exists():complete=False;continue
        base=_read(f)['trial'];r=dict(id=c['id'],parent=c['parent_id'],kind=c['kind'],width=c['width'],zero=base['target'],arms={})
        for role in ('warm','blind'):
            rr=[]
            for j in range(4):
                f=path(c['index'],role,j)
                if not f.exists():complete=False;continue
                z=_read(f);t=z['trial'].get('target');rr.append(dict(sample=j,exact=z['exact'],legal=bool(z['exact']and t and t['legal']),
                    answered=bool(z['exact']and t and t['powered']),following=bool(z['exact']and t and t['next_legal']is True),
                    material=z['material_clocks'],novel_distance=z['distance_to_prior_law'],source=str(f)))
            r['arms'][role]=rr
        rows.append(r)
    means=[(r,r['arms']['warm'][0])for r in rows if r['arms']['warm']]
    rescue=[r['id']for r,a in means if not r['zero']['legal']and a['legal']and a['answered']]
    kept=[r['id']for r,a in means if r['zero']['legal']and a['legal']]
    following=[r['id']for r,a in means if not r['zero']['legal']and a['legal']and a['following']]
    summary={}
    for role in ('warm','blind'):
        summary[role]=dict(any_paid_fault=[r['id']for r in rows if not r['zero']['legal']and any(a['legal']for a in r['arms'][role])],
            any_paid_control_lost=[r['id']for r in rows if r['zero']['legal']and any(not a['legal']for a in r['arms'][role])],
            exact_trials=sum(a['exact']for r in rows for a in r['arms'][role]))
    out=dict(protocol=_hash(PLAN),complete=complete,rows=rows,summary=summary,
        deterministic_mean=dict(answered_repairs=rescue,paid_controls_kept=kept,repair_following=following),
        whole_game_gate=bool(complete and len(rescue)>=2 and len(kept)==4 and following))
    _write(ROOT/'results.json',out);print('TT596 results',out['complete'],out['deterministic_mean'],summary,'whole',out['whole_game_gate'],flush=True)


if __name__=='__main__':
    a=ArgumentParser(description=__doc__);a.add_argument('task',choices=('fit','seal','play','report'));a.add_argument('--core',type=int,default=0);q=a.parse_args()
    play(q.core)if q.task=='play'else globals()[q.task]()
