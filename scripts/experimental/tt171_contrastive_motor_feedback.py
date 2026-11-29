"""One causal cue per actual matched score flip, with a release-held residual test."""
import argparse
from collections import deque
from hashlib import sha256
from pathlib import Path
from time import process_time

import numpy as np

from . import tt171_contrastive_motor_audit as archive
from . import tt42_learning_course as course
from .tt4_transfer_trial import _hash, _read, _write
from .tt19_view_full_game import digest_json
from .tt54_training_speedups import enabled

ROOT=archive.ROOT
PLAN=ROOT/'feedback.protocol.json'
CUES=ROOT/'causal-cues.json'
FIT=ROOT/'held-feedback.json'
AXES=ROOT/'held-axis-audit.json'
mpc=course.mpc
STEP=.28
REG=2.0
N_NULL=96


def seal():
    a=_read(archive.OUT)
    held=a['next_gate']['holdout_ids']
    train=a['next_gate']['train_ids']
    if len(held)!=4 or len(train)<8:
        raise ValueError('Not enough independent causal support')
    spec=dict(schema='tt171-signed-physical-preference-v1',archive=_hash(archive.OUT),
        optical_sha256=_hash(course.OPTIC),train=train,held=held,regularization=REG,step_limit=STEP,
        cue='Only the exact first different issued command. Prior RGB/encoder observations supply x/v, q, recent qdot, '
            'issued references and current ordinary proposed signed move. Use fixed ball-to-blade geometry and '
            'encoder-state scaling specified in the method, no physics sensing and no future learned label feature. '
            'Reproduce the reached native prefix and RGB clock. For every held pair replay each independently and '
            'require identical causal observations, recent frame bytes and encoders exactly. An unavailable RGB '
            'cue is an abstention, not a cue reconstructed from later pixels.',
        learning='Fit ridge on the preference between signed paid and failed actions at exactly the same observed '
            'state. Use the learned action gradient for a novel bounded correction to the ordinary proposal. Compare '
            'scored-only regression to the paid action, context-free matched preference, unchanged ordinary command '
            'and 96 fixed per-release randomly sign-swapped paired preferences. All share the same actual current '
            'action and normalized slew clipping. No lookup, finite list selection, extra motor power, or next score '
            'teacher. Unit-normalize each pair difference before training, one decision per physical release.',
        gate='All four withheld causal states and at least eight training states are required. Actual held correction '
            'must reach positively toward the real paid-minus-failed direction by >= .04 normalized Euclidean '
            'improvement on at least three of four. Its mean improvement must exceed both paid-only and pooled '
            'paired controls by >= .02 and be above the fixed null 95th percentile. Do not issue new controls if this '
            'gate fails. Improving the signed correction label would justify at most one preregistered held physical '
            'test, not be counted as a new paid return.')
    if PLAN.exists() and _read(PLAN)!=spec:
        raise ValueError('Existing causal readout contract changed')
    if not PLAN.exists():_write(PLAN,spec)
    return spec,a


def frame_hash(frames):
    if frames is None:return None
    if isinstance(frames,dict):
        images=[frames[k] for k in sorted(frames)]
    else:
        images=frames
    h=sha256()
    for im in images:
        z=np.ascontiguousarray(im)
        h.update(str(z.shape).encode())
        h.update(z.view(np.uint8))
    return h.hexdigest()


def restore(a,cam,rig,ik,source,tick):
    d=archive.cached(source['file'])
    c,r=d['cards'][source['game']],d['rows'][source['game']]
    a.launch(r['shot'],card=c)
    a.partner.reset(seed=c['seed'])
    vision=mpc.Vision(rig,a.control_dt,raw=True)
    vision.eye=mpc.LearnedOptics(vision.eye,course.OPTIC)
    history=deque(maxlen=3)
    frames_seen=deque(maxlen=4)
    cue=None
    for t in range(tick+1):
        q=a.joints.copy()
        rgb=cam.capture() if t%2==0 else None
        if t>=tick-8 and rgb is not None:
            frames_seen.append([t,frame_hash(rgb)])
        x=mpc.observed(vision,t,rgb,q)
        if t==tick:
            expected=archive.events(r,float(a.data.time))
            if digest_json(expected)!=digest_json(a.events):
                raise ValueError(f'Changed source referee events on physical prefix {c["id"]}')
            p,n=ik.pose(q[:5])
            stamp=vision.eye.latest.time if vision.eye.latest is not None else None
            cue=dict(q=q.tolist(),ref=a.data.ctrl[a._arm_ids[1][2]].tolist(),
                     qd=((q-history[0])/(a.control_dt*len(history))).tolist(),
                     x=None if x is None or x[4]>=-.9 else x.tolist(),
                     blade=p.tolist(),normal=n.tolist(),frame_time=stamp,tick=t,
                     native_prefix=digest_json(expected),recent_frame_sha256=list(frames_seen))
            break
        a.exchange(r['actions'][t],mpc.FAR_COMMAND)
        history.append(q)
    return cue,r['actions'][tick][:5]


def collect():
    p,cat=seal()
    saved=_read(CUES) if CUES.exists() else dict(protocol=_hash(PLAN),rows=[],cpu_s=0.)
    if saved['protocol']!=_hash(PLAN):
        raise ValueError('Causal movie readout incompatible with protocol')
    selected=[r for r in cat['groups'] if r['best']]
    elapsed,prior=process_time(),saved['cpu_s']
    ready=_read(archive.TT150)['ready']
    with enabled(),mpc.centered(ready):
        a=mpc.arena()
        camera,rig,*_=mpc.resources(a)
        try:
            ik=mpc.BladeIK(a)
            for s in selected[len(saved['rows']):]:
                z=s['best'];win,miss=z['paid'],z['miss']
                tick=z['tick'];hold=win['release'] in p['held']
                ctx,old=restore(a,camera,rig,ik,miss,tick)
                if hold:
                    paid_ctx,new=restore(a,camera,rig,ik,win,tick)
                    if paid_ctx!=ctx:
                        raise ValueError(f'Independent held cue was not identical on {win["release"]}')
                else:
                    new=archive.cached(win['file'])['rows'][win['game']]['actions'][tick][:5]
                if not np.allclose(np.array(new)-old,z['first_rate_delta'][:5],atol=1.e-14):
                    raise ValueError('Changed physically issued first action')
                saved['rows'].append(dict(release=win['release'],arrive=s['fingerprint'],held=hold,
                     independently_matched_cue=hold,context=ctx,paid=new,missed=old,
                     covered=ctx['x'] is not None))
                saved.update(cpu_s=prior+process_time()-elapsed,complete=len(saved['rows'])==len(selected))
                _write(CUES,saved)
                print(win['release'],tick,'RGB',ctx['x'] is not None,'held two-fork' if hold else 'training common prefix',flush=True)
        finally:
            a.close()


def context(row):
    c=row['context']
    p=np.asarray(c['blade'])
    x=np.asarray(c['x'])
    q=np.asarray(c['q'])
    ref=np.asarray(c['ref'])
    qd=np.asarray(c['qd'])
    # Relative ball offset at the known body, not true interception estimates.
    value=np.r_[(x[:3]-p)/[.25,.80,.18],x[3]/.85,(x[4]+3.8)/1.3,x[5]/1.75,
                (ref-q)[2:4]/.18,qd[2:4]/3.2]
    return np.r_[1.,.50*np.clip(value,-2.,2.)]


def ridge(X,Y):
    return np.linalg.solve(X.T@X+REG*np.eye(X.shape[1]),X.T@Y)


def gradient(train,sign=None,pooled=False):
    X=np.stack([context(r) for r in train])
    if pooled:X=X[:,:1]
    pair=np.array([np.asarray(r['paid'])-r['missed'] for r in train])
    pair/=np.linalg.norm(pair,axis=1,keepdims=True)
    phi=(X[:,:,None]*pair[:,None,:]).reshape((len(X),-1))
    y=np.ones(len(phi)) if sign is None else np.asarray(sign)
    return ridge(phi,y).reshape((X.shape[1],5))


def bounded(old,change):
    delta=np.asarray(change,dtype=float)
    peak=np.max(np.abs(delta))
    if peak<1.e-12:return np.asarray(old)
    return np.clip(np.asarray(old)+STEP*delta/peak,-.8,.8)


def metrics(c,r):
    old=np.asarray(r['missed'])
    paid=np.asarray(r['paid'])
    cand=np.asarray(c)
    delta=cand-old
    desired=paid-old
    return dict(movement=cand.tolist(),improvement=float(np.linalg.norm(desired)-np.linalg.norm(paid-cand)),
         cosine=float(delta@desired/(np.linalg.norm(delta)*np.linalg.norm(desired))) if np.any(delta) else None,
         novel=bool(np.linalg.norm(delta)>.015 and np.linalg.norm(paid-cand)>.015))


def fit():
    p,a=seal()
    d=_read(CUES)
    if not d['complete'] or d['protocol']!=_hash(PLAN):
        raise ValueError('Readout receipt incomplete')
    train=[r for r in d['rows'] if not r['held'] and r['covered']]
    held=[r for r in d['rows'] if r['held'] and r['covered']]
    output=dict(protocol=_hash(PLAN),cues=_hash(CUES),training=len(train),held=len(held),rows=[],advance=False)
    if len(train)<8 or len(held)!=4:
        output['why']='Insufficient independent causal RGB coverage'
        _write(FIT,output)
        return output
    G=gradient(train)
    F=gradient(train,pooled=True)
    direct=ridge(np.stack([context(r) for r in train]),np.array([r['paid'] for r in train]))
    for r in held:
        x=context(r);old=r['missed']
        pred=dict(contrastive=bounded(old,x@G),pooled_paired=bounded(old,F[0]),
                    winning_only=bounded(old,x@direct-old),ordinary=old)
        output['rows'].append(dict(release=r['release'],policy={k:metrics(v,r) for k,v in pred.items()}))
    key='contrastive'
    aggregate={k:float(np.mean([r['policy'][k]['improvement'] for r in output['rows']])) for k in pred}
    rng=np.random.default_rng(171709)
    null=[]
    for _ in range(N_NULL):
        Q=gradient(train,sign=rng.choice([-1,1],size=len(train)))
        null.append(float(np.mean([metrics(bounded(r['missed'],context(r)@Q),r)['improvement'] for r in held])))
    q95=float(np.quantile(null,.95))
    positive=sum(r['policy'][key]['improvement']>=.04 and r['policy'][key]['novel'] for r in output['rows'])
    advance=bool(positive>=3 and aggregate[key]>=max(aggregate['winning_only'],aggregate['pooled_paired'])+.02
                     and aggregate[key]>q95)
    output.update(advance=advance,positive_novel_improvements=positive,means=aggregate,
                  shuffled_pair_sign_null95=q95,null=null,coefficients=G.tolist())
    _write(FIT,output)
    print('TT171 held signed corrections',aggregate,'positive',positive,'advance',advance,flush=True)
    return output


def axis_report():
    """Describe signed failures without changing the already adjudicated gate."""
    p=_read(FIT);d=_read(CUES)
    if p['cues']!=_hash(CUES):
        raise ValueError('Cues differ from the issued report')
    names=('shoulder_pan','shoulder_lift','elbow_flex','wrist_flex','wrist_roll')
    groups={r['release']:r for r in d['rows'] if r['held']}
    out=dict(fit=_hash(FIT),axes=names,descriptive_active_difference=.10,rows=[],primary_axis_ties='first axis')
    for r in sorted(p['rows'],key=lambda q:q['release']):
        exp=groups[r['release']]
        y=np.asarray(exp['paid'])-exp['missed']
        main=int(np.argmax(abs(y)))
        active=abs(y)>=.10
        vv={}
        for k,v in r['policy'].items():
            if k=='ordinary':continue
            delta=np.asarray(v['movement'])-exp['missed']
            matches=active&(np.sign(y)==np.sign(delta))&(abs(delta)>1.e-8)
            vv[k]=dict(correct=int(matches.sum()),active=int(active.sum()),
                       primary_sign_correct=bool(matches[main]),actual_proposal_delta=delta.tolist())
        out['rows'].append(dict(release=r['release'],actual_paid_minus_missed=y.tolist(),
                                dominant_axis=names[main],readout=vv))
    _write(AXES,out)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('stage',choices=('seal','collect','fit','axes'))
    {'seal':seal,'collect':collect,'fit':fit,'axes':axis_report}[ap.parse_args().stage]()
