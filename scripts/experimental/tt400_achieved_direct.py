"""One direct joint update using demonstrated achieved motion and empirical tracking response."""
from argparse import ArgumentParser
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import (tt391_residual_direct as source, tt392_mixed_demonstrations as mixed,
               tt394_wide_motor_corpus as wide, tt386_direct_rehearsal as direct)
from .tt19_view_full_game import digest_json
from .tt381_joint_height_report import ledger, summary
from .tt4_transfer_trial import _hash, _read, _write

ROOT=Path('artifacts/tt400_achieved_direct')
PLAN=ROOT/'protocol.json'
MODEL=ROOT/'policy.npz'
RESULT=ROOT/'results.json'
LAW,G,MP=source.law,source.G,source.MP
LANES=slice(None,5)
EAR=1/60.
SIGMA=.82
DAMP=.042
CAP=.38
CENTERS=288
MIN_MOTION=.15
ROLES=('command','achieved')
PANELS=('tt381','held')
FIELD_KEYS=('center','scale','median','gate','weights')


def provenance():
    fresh=source.transfer.assign()['decks']; deck=LAW.seal()['full_active']
    exclude={c['id'] for z in (fresh['held'],deck) for c in z['assessment']}
    mplan=_read(mixed.PLAN); m=LAW.h.finished(mixed.OUT,8)
    wp=wide.ROOT/'corpus.json'; w=_read(wp);d=_read(wide.SOURCE)
    if (m['cards']!=mplan['cards'] or m['cards']!=fresh['practice']['assessment'] or
        w['source_sha256']!=_hash(wide.SOURCE) or len(w['points'])!=len(d['rows']) or len(w['points'])!=24):
        raise ValueError('The two archived synchronized teacher sources are incomplete')
    paths=[wp,wide.SOURCE,mixed.PLAN,mixed.OUT,G.weights(mixed.OUT),source.PLAN,source.POLICY,
           Path(source.__file__),Path(direct.__file__),Path(__file__),LAW.PLAN,LAW.ROOT/'active-plan.json',
           source.transfer.PLAN,MP.BANK,G.COURSE.OPTIC,*(source.ROOT/(r+'-mixed.json.gz') for r in PANELS)]
    streams=[]
    def push(i,tag,row,ready,x,q,ref):
        x=np.array([np.full(6,np.nan) if z is None else z for z in x],float)
        q=np.asarray(q,float);r=np.asarray(ref,float);u=np.asarray(row['actions'],float)
        if (i!=row['shot']['id'] or i in exclude or not x.shape==q.shape==r.shape==u.shape
                or not np.all(np.isfinite(np.c_[q,r,u]))):raise ValueError('Invalid physical teacher clocks or held overlap')
        streams.append(dict(id=i,source=tag,home=np.array(ready),x=x,q=q,r=r,u=u,
                            awards=np.array([k['landing'] for k in row['score']['shots'] if k['side']==1]),
                            own=row['score']['learner'],far=row['score']['opponent']))
    for i,r in zip(w['points'],d['rows'],strict=True):
        j=Path(i['path']);paths.append(j)
        if i['sha256']!=_hash(j):raise ValueError('Observed teaching commands changed')
        with np.load(j) as q:
            if not np.array_equal(q['u'],r['actions']) or q['missing'] or q['max_search_error']>1.e-8:
                raise ValueError('Replay public parity is not established')
            push(i['id'],'ordinary',r,d['ready'],q['x'],q['q'],q['ref'])
    for c,r in zip(m['cards'],m['rows'],strict=True):
        if r['tt381']['role']!='mixed' or r['tt392_plan_sha256']!=_hash(mixed.PLAN):raise ValueError('Incorrect mixed teaching rate tape')
        q=r['tt392']; push(c['id'],'mixed',r,m['ready'],q['x'],q['q'],q['ref'])
    if len({b['id'] for b in streams})!=len(streams) or any(not np.array_equal(b['home'],streams[0]['home']) for b in streams):
        raise ValueError('Different fixture or repeated physical release in teaching')
    return streams,{str(x):_hash(x) for x in paths}


def dynamics_input(q,v,back,e,command,home):
    p=np.clip((q-home)/.75,-3.,3.); u=np.asarray(command)
    return np.concatenate((np.ones((*q.shape[:-1],1)),p,v,back,e,u,p*v,p*e,p*u),axis=-1)


def fit_response(blocks,stride):
    reg=.040
    X=[];Y=[]; receipt=[]
    for row in blocks:
        q,r,u=(row[k][:,LANES] for k in ('q','r','u')); h=row['home'][LANES];
        if len(q)<5:continue
        v=np.diff(q,axis=0)/stride; k=np.arange(2,len(q)-1)
        active=(np.max(abs(v[k-1]),axis=1)>.035)|(np.max(abs(u[k]),axis=1)>.075)
        # All genuine transitions contribute, including missed and passive
        # motion. Weight each original game, not how long its rally lasted.
        weight=(.17+.83*active)/np.sqrt(len(k));
        x=dynamics_input(q[k],v[k-1],v[k-2],(r[k]-q[k])/stride,u[k],h)
        y=v[k]; X.append(x*np.sqrt(weight[:,None])); Y.append(y*np.sqrt(weight[:,None]));
        receipt.append(dict(id=row['id'],rows=len(k),moving=int(active.sum())))
    x,y=np.vstack(X),np.vstack(Y)
    coef=np.linalg.solve(x.T@x+reg*np.eye(x.shape[1]),x.T@y)
    return coef,receipt


def affine(W,q,home):
    """Pose-conditioned causal matrices, fixed locally for two controls."""
    p=np.clip((q-home)/.75,-3.,3.)
    aw,bw,ew,uw,ap,ep,up=(W[k:k+5] for k in (6,11,16,21,26,31,36))
    return W[0]+p@W[1:6],(aw+p[:,None]*ap).T,bw.T,(ew+p[:,None]*ep).T,(uw+p[:,None]*up).T


def horizon(W,q,v,back,e,u,follow,home,free=None):
    """Average encoder displacement and terminal secant under two issues.

    The direct inverse uses only the algebraic derivative with respect to the
    *first* command. The other input is a constant continuation of the one
    newly taught direct signal. No future command is selected or retained.
    """
    b,A,O,E,B=affine(W,q,home)
    v1=b+A@v+O@back+E@e+B@u
    v2=b+A@v1+O@v+E@(e+u-v1)+B@follow
    S=(A-E)@B+E
    jac=np.vstack(((B+S)*.5,S))
    if free is not None:jac=jac*np.asarray(free)[None,:]
    return np.r_[.5*(v1+v2),v2],jac


def curriculum(blocks,stride,limits):
    rows=[]; receipts=[]; a,b=limits
    teacher=source.Corrected()
    with np.load(MP.BANK) as f:raw=MP.DeepField(f,'local')
    for p in blocks:
        x,q,r,u=(p[k] for k in ('x','q','r','u'));n=len(q);home=p['home']; sid=p['id']
        if n>1 and not np.allclose(np.clip(r[:-1]+u[:-1]*stride,a,b),r[1:],rtol=0,atol=5e-6):
            raise ValueError('The recorded signed command did not issue the recorded next reference')
        incumbent=teacher.play(raw,home,stride,a,b);incumbent.begin(); stamp=source.Features(home)
        chosen=[]; intervals=set()
        for k in range(n):
            opt=x[k] if np.isfinite(x[k]).all() else None
            base,_,_=incumbent.command(opt,q[k],r[k],stride,a,b)
            key=stamp.stamp(opt,q[k],r[k],base)
            if key is None or not (2<=k<n-2 and -1.82<opt[1]<.30 and abs(opt[4])>.9):continue
            j=int(np.searchsorted(p['awards'],k*EAR));l=k*EAR
            next_=p['awards'][j]-l if j<len(p['awards']) else 99.
            prev=l-p['awards'][j-1] if j>0 else 99.
            good=next_<=1.45 if opt[4]<0. else (next_<=1.28 or prev<=.18)
            # These are actual later measured encoder samples from the
            # historical lesson, never reference targets or runtime inputs.
            disp=(q[k+2,LANES]-q[k,LANES])/(2*stride[LANES]); terminal=(q[k+2,LANES]-q[k+1,LANES])/stride[LANES]
            past=(q[k,LANES]-q[k-1,LANES])/stride[LANES]; older=(q[k-1,LANES]-q[k-2,LANES])/stride[LANES]
            movement=bool(max(np.max(abs(disp)),np.max(abs(terminal)))>MIN_MOTION)
            active=bool(good and movement)
            if active:intervals.add(j)
            y=np.r_[disp,terminal,u[k,LANES]-base[LANES]]
            chosen.append((sid,key,y,active,q[k,LANES],past,older,(r[k,LANES]-q[k,LANES])/stride[LANES],
                           u[k,LANES],u[k+1,LANES],home[LANES],base[LANES]))
        receipts.append(dict(id=sid,source=p['source'],physical_controls=n,visible=len(chosen),
                             actual_paid=p['own'],actual_far=p['far'],active=sum(y[3] for y in chosen),reward_intervals=len(intervals)))
        rows.extend(chosen)
    keys=('id','X','Y','active','q','v','prev','lag','u','follow','home','base')
    z={k:np.array(v) for k,v in zip(keys,zip(*rows,strict=True),strict=True)}
    if any(not np.isfinite(x).all() for x in z.values()):raise ValueError('Non-finite teacher field')
    return z,receipts


def fit_intention(z,mask):
    X,Y,g,ids=(z[k][mask] for k in ('X','Y','active','id'));median=np.median(X,axis=0);s=np.quantile(X,[.10,.90],axis=0)
    minimum=np.r_[np.full(3,.11),np.full(3,.65),np.full(6,.035),np.full(5,.07),
                  np.full(5,.60),np.full(5,.035),np.full(5,.16)]
    scale=np.maximum((s[1]-s[0])*.5,minimum); X=np.clip((X-median)/scale,-6.,6.)
    _,ind,freq=np.unique(ids,return_inverse=True,return_counts=True); weight=1/np.sqrt(freq[ind]); rng=np.random.default_rng(400021226)
    select=[]
    for m,n in ((g,200),(~g,CENTERS-200)):
        choices=np.flatnonzero(m);w=weight[choices];select.extend(rng.choice(choices,n,replace=False,p=w/w.sum()))
    center=X[select]; A=np.c_[np.ones(len(X)),source.radial(X,center,SIGMA)]
    return dict(center=center,scale=scale,median=median,gate=source.weight(A,g.astype(float),weight,.004),
                weights=source.weight(A[g],Y[g],weight[g],.013))


def intention(field,key):
    x=np.clip((np.atleast_2d(key)-field['median'])/field['scale'],-6.,6.);
    r=source.radial(x,field['center'],SIGMA); L=np.c_[np.ones(len(x)),r]
    g=np.clip((L@field['gate']-.32)/.46,0.,1.)*np.clip((r.max(1)-.16)/.38,0.,1.)
    return g,L@field['weights']


def deviation(W,q,v,older,e,u,home,attained,free=None):
    nominal,J=horizon(W,q,v,older,e,u,u,home,free)
    w=np.r_[np.full(5,1.),np.full(5,.66)]; A=w[:,None]*J
    y=w*(attained-nominal)
    # Empirical inverse with an anchored motion prior. An ill-conditioned
    # observed direction cannot amplify an intended correction beyond cap.
    d=np.linalg.solve(A.T@A+DAMP*np.eye(5),A.T@y)
    return np.clip(d,-CAP,CAP)


def validate(z,where,field,model):
    y=z['Y'][where];g,p=intention(field,z['X'][where]); base=z['base'][where]; actual=z['u'][where]
    sent=np.clip(base+g[:,None]*p[:,10:],-.8,.8); movement=z['active'][where];pred=[];tracker=[]; proposed=[]
    for k,(q,v,b,e,u,l,h) in enumerate(zip(*(z[a][where] for a in ('q','v','prev','lag','u','follow','home')),strict=True)):
        pred.append(horizon(model,q,v,b,e,u,l,h)[0]);tracker.append(np.r_[v,v])
        proposed.append(np.clip(sent[k]+g[k]*deviation(model,q,v,b,e,sent[k],h,p[k,:10]),-.8,.8))
    mse=lambda a,b:float(np.sqrt(np.mean((a-b)**2)))
    out=dict(old_distinct_visible_rows=int(len(y)),old_distinct_active_rows=int(movement.sum()),
             motor_actual_two_control_step_rad=mse(np.asarray(pred)[movement],y[movement,:10])*direct.STRIDE,
             persistence_two_control_step_rad=mse(np.asarray(tracker)[movement],y[movement,:10])*direct.STRIDE,
             learned_achieved_target_step_rad=mse(p[movement,:10],y[movement,:10])*direct.STRIDE,
             wire_command_rms_error=mse(sent[movement],actual[movement]),
             achieved_inverse_command_rms_error=mse(np.asarray(proposed)[movement],actual[movement]),
             original_command_rms_error=mse(base[movement],actual[movement]),gain_changes=mse(np.asarray(proposed)[movement],sent[movement]))
    return out


def seal():
    if PLAN.exists():
        p=_read(PLAN)
        if p['policy_sha256']!=_hash(MODEL) or any(_hash(Path(f))!=h for f,h in p['pins'].items()):
            raise ValueError('TT400 source, archived controls or fit changed')
        return p
    episodes,pins=provenance(); stride,lo,hi=source.rails();z,lesson=curriculum(episodes,stride,(lo,hi));
    assert len(episodes)==32 and sum(q['own'] for q in episodes if q['source']=='mixed')==39
    grouped=sorted({r['id'] for r in episodes},key=lambda v:digest_json(['TT400 archived response validation',v]))
    held=grouped[:8];allowed=~np.isin(z['id'],held)
    model,used=fit_response([row for row in episodes if row['id'] not in held],stride[LANES]); field=fit_intention(z,allowed)
    val=validate(z,~allowed,field,model)
    response,led=fit_response(episodes,stride[LANES]); result=fit_intention(z,np.ones(len(z['X']),bool));
    ROOT.mkdir(exist_ok=True,parents=True);np.savez_compressed(MODEL,**result,body=response)
    protocol=dict(pins=pins,policy_sha256=_hash(MODEL),complete_source_releases=grouped,archive_validation_releases=held,
                  raw_physical_controls=sum(len(q['q']) for q in episodes),motion_fit=led,paid_targets=lesson,validation=val,
                  roles=list(ROLES),panels=list(PANELS),native_source_reader='TT391 recovered paid direct',
                  design='From the original TT394 and TT392 synchronized public camera and real encoder/issued rates, learn a '
                         'local readout of actual average two-control joint displacement and final one-control velocity '
                         'on rewarded recorded receives. A separate empirical joint tracking response uses all original '
                         'transitions, including misses. The same intention field also learns immediate signed command '
                         'residuals to TT391. Archived release-level separation checks error before physical tests.',
                  comparison='Both new roles use the shared command readout, gate, calibration and original TT391 fallback. '
                             'Only the achieved role adds one bounded damped algebraic correction for the demonstrated '
                             'realized displacement and velocity. It uses a two-clock local actuator response, not a plan. '
                             'Only one current command is issued, with no sampling, future-stroke reference, IK, simulated '
                             'contact, native near planner, teacher, trajectory playback or reward labels online. Run all '
                             'preassigned complete TT381 and TT388 games under the unchanged powered mixed law. No tuning '
                             'from examined launches. Retain scores, misses and exact incoming changes for all roles.')
    _write(PLAN,protocol);print('TT400 trained',len(episodes),len(z['X']),int(z['active'].sum()),val,flush=True)
    return protocol


class Policy:
    def __init__(self,incumbent,role,model,home):
        self.core=incumbent; self.role=role; self.model=model; self.home=home; self.policy_hash=_hash(MODEL)
        self.calls=Counter();self.dist=[]

    def begin(self):
        self.core.begin();self.feat=source.Features(self.home);self.calls.clear();self.q1=self.q2=None

    def command(self,x,q,ref,stride,lo,hi):
        base,_,_=self.core.command(x,q,ref,stride,lo,hi); direct_u=base.copy()
        key=self.feat.stamp(x,q,ref,base); old1=q if self.q1 is None else self.q1;old2=old1 if self.q2 is None else self.q2
        self.q2,self.q1=self.q1,q.copy()
        if key is None or not (-1.82<x[1]<.30 and abs(x[4])>.9):return direct_u,None,0
        self.calls['observable_receive']+=1
        g,y=intention(self.model,key); gate=float(g[0]);goal=y[0]
        if gate>0.:
            self.calls['command_head']+=1
            step=stride[LANES]; r=ref[LANES]; p=q[LANES]; sent=direct_u[LANES];
            low=np.maximum(-.8,(lo[LANES]-r)/step); high=np.minimum(.8,(hi[LANES]-r)/step)
            sent[:]=np.clip(sent+gate*np.clip(goal[10:],-1.6,1.6),low,high)
            if self.role=='achieved':
                v=(p-old1[LANES])/step; older=(old1[LANES]-old2[LANES])/step
                du=deviation(self.model['body'],p,v,older,(r-p)/step,sent,self.home[LANES],goal[:10]);
                alt=np.clip(sent+gate*du,low,high)
                self.calls['inverse_changed']+=int(not np.array_equal(sent,alt)); self.calls['inverse_over_0.06']+=int(np.max(abs(alt-sent))>.06)
                sent[:]=alt
        return direct_u,key,int(np.sign(x[4]))


def path(role,panel):return ROOT/f'{role}-{panel}.json.gz'


def run(role,panel):
    p=seal(); dest=path(role,panel);src=source.ROOT/(panel+'-mixed.json.gz')
    if dest.exists() and any(r['tt400']['protocol_sha256']!=_hash(PLAN) or r['tt400']['role']!=role for r in _read(dest)['rows']):
        raise ValueError('Prior full-game checkpoint belongs to another policy')
    original=source.Corrected();
    with np.load(MODEL,allow_pickle=False) as f:model=dict(f)
    def play(*args,**kwargs):
        r0=original.play(args[9],np.asarray(args[6]),args[3],args[4],args[5]); d=Policy(r0,role,model,np.asarray(args[6]));
        r=direct.play(d)(*args,**kwargs);r['tt400']=dict(role=role,protocol_sha256=_hash(PLAN),readouts=dict(d.calls))
        print('TT400',role,panel,args[7]['id'],r['score']['learner'],r['score']['opponent'],dict(d.calls),flush=True)
        return r
    with (source.transfer.assignment('held') if panel=='held' else nullcontext(),
          patch.object(G,'ContinuePlayer',direct.Checkpoint),patch.object(MP,'play',play)):
        source.benchmark.play(LAW.SOURCE,dest,'mixed')
    a=LAW.h.finished(src,LAW.N);b=LAW.h.finished(dest,LAW.N)
    if (a['cards']!=b['cards'] or a['plan_sha256']!=b['plan_sha256'] or
            any(q['planner'] or q['searches'] or q['tt386']['candidate_rollouts'] or q['tt386']['runtime_training_only_observer']
                for q in b['rows'])):raise ValueError('Original full-game assignment or direct command integrity failed')
    return b


def summarize():
    seal(); result={}
    for layout in PANELS:
        paths=dict(source=source.ROOT/(layout+'-mixed.json.gz'),**{r:path(r,layout) for r in ROLES})
        cases={k:LAW.h.finished(p,LAW.N) for k,p in paths.items()};cards=cases['source']['cards'];
        if any(z['cards']!=cards for z in cases.values()):raise ValueError('A prescheduled physical launch is missing')
        score={k:summary([ledger(c,r) for c,r in zip(cards,d['rows'],strict=True)]) for k,d in cases.items()}
        cmp={}
        for a,b in (('source','command'),('source','achieved'),('command','achieved')):
            contrast=[];sig=[]
            for c,x,y in zip(cards,cases[a]['rows'],cases[b]['rows'],strict=True):
                def physical(r):
                    actual={j['leg']:j['tt381']['actual_arrival_sha256'] for j in r['tt278']};of={j['leg']:j for j in r['placements']['delivered']}
                    return {(i,actual[i]):dict(touch=bool(w['near_contact']),paid=bool(w['near_landed']),
                                                answered=bool(w['near_landed'] and i+1 in of)) for i,w in of.items()}
                l,r=physical(x),physical(y); cases_exact=[dict(leg=i[0],arrival=i[1],before=l[i],after=r[i]) for i in sorted(l.keys()&r.keys())];
                delta=y['score']['learner']-x['score']['learner'];sig.append(delta)
                contrast.append(dict(id=c['id'],exact=cases_exact,delta=delta,same_actions=x['actions']==y['actions'],
                                     timing=y['tt386']['decisions_after_camera_cpu_s'],extra=y['tt400']['readouts']))
            ar=np.asarray(sig);cmp[a+'_to_'+b]=dict(wins=int(np.sum(ar>0)),losses=int(np.sum(ar<0)),ties=int(np.sum(ar==0)),
                                                    total_excluding_largest=int(ar.sum()-ar[np.argmax(abs(ar))]),points=contrast)
        result[layout]=dict(tapes={k:_hash(v) for k,v in paths.items()},roles=score,comparisons=cmp)
    doc=dict(plan_sha256=_hash(PLAN),panels=result); _write(RESULT,doc);return doc


if __name__=='__main__':
    a=ArgumentParser(description=__doc__);a.add_argument('action',choices=('fit','run','report'))
    a.add_argument('--role',choices=ROLES,default='achieved');a.add_argument('--panel',choices=PANELS,default='held'); p=a.parse_args()
    if p.action=='fit':seal()
    elif p.action=='report':summarize()
    else:run(p.role,p.panel)
