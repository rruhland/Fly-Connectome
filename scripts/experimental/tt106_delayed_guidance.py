"""Check whether the coach can fade in after the canted pupil has reached another state."""

from copy import deepcopy
from pathlib import Path

import numpy as np
from scipy.stats import qmc

from . import tt106_self_course as stage
from .tt4_transfer_trial import _hash,_read,_write
from .tt19_view_full_game import digest_json

ROOT=stage.ROOT
PLAN=ROOT/'delayed.protocol.json'
OUT=ROOT/'delayed-guidance.json.gz'
DELAYS=(5,10)
tt,mpc=stage.tt,stage.mpc
ZERO=stage.ZERO


def roster():
    p=_read(stage.PLAN)
    d=_read(stage.PRACTICE)
    if not d['complete']:
        raise ValueError('Finish the native training cohort first')
    arms=[]
    for i,r in enumerate(d['rows']):
        for lesson in r['lessons']:
            if lesson.get('teacher'):
                arms.append((i,r,lesson))
    # One independent attained example per important clock/location
    # stratum, selecting in acquisition order before running the assay.
    def bucket(item):
        _,_,r=item
        x=r['target']['receive_line']['xyz'][0]
        if r['height']<1.005 and abs(x)<.10:
            return 'center-low'
        if r['height']<1.005 and (x>=.176 or x<=-.237):
            return 'wing-low'
        if r['height']>=1.047 and (x>=.176 or x<=-.237):
            return 'wing-routine'
        return None
    try:
        arms=[next(a for a in arms if bucket(a)==role) for role in ('center-low','wing-low','wing-routine')]
    except StopIteration as e:
        raise ValueError('Insufficient actually scored teacher roots covering all three phase strata') from e
    plan=dict(schema='tt106-delayed-own-1',practice=_hash(stage.PRACTICE),model=_hash(stage.MODEL),
              cases=[[r['id'],x['leg']] for i,r,x in arms],delay_ticks=list(DELAYS),
              rule='Take the first real earned training corrections. Preserve the actual student’s later action prefix, '
                   'measure that attained state with normal public cameras, and try the original same-clock tutor suffix. '
                   'If it fails, optimize around the known earned full motion in the training-only native body. '
                   'Score the exact same incoming, real legal return and actual answer. No new performance claim.')
    if not PLAN.exists():
        _write(PLAN,plan)
    if _read(PLAN)!=plan:
        raise ValueError('Changed frozen guide-fading comparison')
    return p,arms


def incoming(a,cam,rig,c,row,lesson,delay):
    start=lesson['tick']
    end=start+delay
    a.launch(row['launch'],card=c)
    a.partner.reset(seed=c['seed'])
    eye=mpc.Vision(rig,a.control_dt,raw=True)
    eye.eye=mpc.LearnedOptics(eye.eye,tt.COURSE.OPTIC)
    prior=None
    q=a.joints.copy()
    for i,u in enumerate(row['actions'][:end]):
        mpc.observed(eye,i,cam.capture() if i%2==0 else None,q)
        prior=q
        a.exchange(u,mpc.FAR_COMMAND)
        q=a.joints.copy()
    witness=[e for e in row['events'] if e['time']<=a.data.time+2e-9]
    if digest_json(witness)!=digest_json(a.events):
        raise ValueError('Delayed guide did not retain the learner’s native prefix')
    view=mpc.observed(eye,end,cam.capture() if end%2==0 else None,q)
    if view is None or view[4]>=-.95 or any(e.get('side')==1 and e['kind']=='contact' and e['step']>=start
                                          for e in a.events):
        return None
    return dict(tick=end,state=stage.State(a),eye=deepcopy(eye),first=view.copy(),previous=prior,
                prefix=row['actions'][:end],observed_y=float(view[1]),joint=q.tolist())


def nearby(a,coach,lesson,entry,delay,seed):
    entry['state'].restore(a)
    step,lo,hi=tt.library.limits(a)
    ref=a.data.ctrl[a._arm_ids[1][2]].copy()
    # At the original teacher fork that pointer can be one camera sample
    # off. The teacher's captured actual first reference, before issuing any
    # command, is authoritative data for this retrospective exercise.
    original=np.asarray(lesson['teacher']['dense'][0][3])
    legacy=lesson['teacher']['motion']
    reference=tt.library.references(legacy,original,step,lo,hi)
    n=max(34,len(legacy)+32-delay)
    rng=np.random.default_rng(seed)
    params=2*qmc.Sobol(17,scramble=True,seed=int(rng.integers(1,2**30))).random_base2(7)[:96]-1
    params[:4,:]=0.
    params[:4,-1]=[-.73,-.33,.0,.41]
    response=[]
    for rep in range(2):
        t=np.arange(1,n+1)[None,:]
        use=np.clip(t+delay+3.7*params[:,16,None],0,len(reference)-1)
        lo_i=use.astype(int); hi_i=np.minimum(len(reference)-1,lo_i+1)
        k=(use-lo_i)[:,:,None]
        planned=(1-k)*reference[lo_i]+k*reference[hi_i]
        fade=np.maximum(0,1-t/12.)
        planned+=fade[:,:,None]*(ref-reference[delay])
        at=max(10,(lesson['teacher']['contact']['time_s']*60-entry['tick']))
        onset=np.clip(t/max(6,at*.57),0,1); onset=onset*onset*(3-2*onset)
        near=np.clip((t-at)/9,-1,1)
        planned[:,:,:5]+=onset[:,:,None]*(.18*params[:,None,:5]+.139*near[:,:,None]*params[:,None,5:10])
        planned[:,:,:5]+=.17*(1-near**2)[:,:,None]*params[:,None,10:15]
        f=np.zeros((len(planned),9))
        u,v=coach.p.core.trajectories(planned,stage.AIM,min(.90,at/60+.27),feedback=f)
        loss,legal=mpc.cost(v,f)
        order=np.argsort(loss)
        for j in order[:6]:
            if legal[j]:
                last=int(np.ceil((v[j,1]+.14)*60))
                response.append((float(loss[j]),u[j,:last].tolist(),float(v[j,12])))
        if rep==0:
            ix=np.r_[order[:14],rng.choice(order[:14],42)]
            params=params[ix].copy()
            params[14:]+=rng.normal(0,.46,size=(42,17))
            params=np.clip(params,-2.,2.)
    result=[]
    for price,cmd,r in sorted(response,key=lambda x:x[0]):
        if any(np.mean(abs(np.asarray(cmd[:18])-np.asarray(other[1][:18])))<.029 for other in result):
            continue
        result.append((price,cmd,r))
        if len(result)==3:
            break
    return result


def run():
    p,rows=roster()
    m,ready,_=tt.material()
    o=_read(OUT) if OUT.exists() else dict(protocol=_hash(PLAN),rows=[],complete=False)
    if o['protocol']!=_hash(PLAN):
        raise ValueError('Different guided acquisition')
    if o['complete']:
        return
    with tt.school.enabled(),tt.system.installed(m['v'],m['mount']),mpc.centered(ready):
        a=mpc.arena();cad=mpc.arena(width=64,height=48,detail='cad')
        cam,rig,*_=mpc.resources(a)
        guard=tt.school.physical.GripClearance(cad.model,stock=True)
        coach=stage.Coach(a)
        try:
            for index,row,z in rows[len(o['rows']):]:
                c=p['train'][index]; leg=z['leg']
                case=dict(id=c['id'],leg=leg,origin_clock=z['tick'],variants=[])
                for delay in DELAYS:
                    probe=incoming(a,cam,rig,c,row,z,delay)
                    if probe is None:
                        case['variants'].append(dict(delay=delay,unobserved=True))
                        continue
                    u=z['teacher']['motion'][delay:]+[ZERO]*140
                    original=stage.physical_lesson(a,guard,cam,c,probe,leg,u,z['target'],collect=True)
                    def good(k):
                        return k is not None and k['answered'] and not k['clearance']['penetration_samples'] and k['contact']
                    if good(original):
                        result=original; value='delayed-open'
                    else:
                        result=None; value=None
                        for _,u,_ in nearby(a,coach,z,probe,delay,[106178,c['seed'],leg,delay]):
                            outcome=stage.physical_lesson(a,guard,cam,c,probe,leg,u+[ZERO]*140,z['target'],collect=True)
                            if good(outcome) and len(outcome['dense'])>=5:
                                result=outcome;value='retaught-from-attained'
                                break
                    if result:
                        check=stage.physical_lesson(a,guard,cam,c,probe,leg,result['motion'],z['target'],collect=False)
                        if not good(check) or digest_json(result['events'])!=digest_json(check['events']):
                            raise ValueError('The newly faded or retaught branch did not repeat')
                        result['repeat_sha256']=digest_json(result['events'])
                    earlier=row['actions'][z['tick']:z['tick']+delay]
                    distinct=sum(u!=v for u,v in zip(earlier,z['teacher']['motion'][:delay],strict=True))
                    case['variants'].append(dict(delay=delay,mode=value,pose_y=probe['observed_y'],
                                                 different_earlier_actions=distinct,encoder_in=probe['joint'],
                                                 old_suffix=original,result=result))
                    print('TT106 delayed',c['id'],leg,delay,value,
                          None if result is None else result['contact']['radial_m'],flush=True)
                o['rows'].append(case)
                o['complete']=len(o['rows'])==len(rows)
                _write(OUT,o)
        finally:
            cam.close();cad.close();a.close()


def acquire():
    """A separate expanded policy, only if the physical acquisition really scales."""
    rerun=_read(OUT)
    if not rerun['complete']:
        raise ValueError('The delayed transfer course is incomplete')
    got=[]
    for row in rerun['rows']:
        for variant in row['variants']:
            w=variant.get('result')
            if w and variant['different_earlier_actions'] and len(w['dense'])>=5:
                got.append((row['id'],row['leg'],w))
    if len({a for a,_,_ in got})<2:
        return None
    doc=_read(stage.PRACTICE)
    for release,leg,vector in got:
        r=next(z for z in doc['rows'] if z['id']==release)
        r['lessons'].append(dict(leg=leg,teacher=vector))
    final=ROOT/'student-delayed.npz'
    meta=stage.fit(doc,final)
    meta.update(source=_hash(OUT),new_strokes=len(got),new_release_groups=len({r for r,_,_ in got}),
                more_dense=sum(len(v['dense']) for _,_,v in got),
                role='Supplemental practice only. These early clock variants target already visited releases, not new training '
                     'release groups, and have not been assessed on new games. The official student checkpoint is unchanged.')
    _write(ROOT/'student-delayed.json',meta)
    print(meta,flush=True)


if __name__=='__main__':
    run()
    acquire()
