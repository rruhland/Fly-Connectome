"""Signed-rate shooting through the live public native twin's moving encounter."""
from argparse import ArgumentParser
from collections import deque
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import tt371_long_ordinary as course, tt361_exact_transfer as exact
from . import tt343_capture_launch as bridge, tt337_synergy_candidates as sight
from .tt19_view_full_game import digest_json
from .tt29_rally_physics import NET_TOP, TABLE_TOP
from .tt4_transfer_trial import _hash, _read, _write

ROOT=Path('artifacts/tt383_contact_shooting')
PLAN=ROOT/'protocol.json'
RESULT=ROOT/'results.json'
BASE=course.ROOT/'fresh-six.json.gz'
PAID=Path('artifacts/tt347_departure_rate/paid-goals.json')
NOMINAL_CPP=Path('scripts/experimental/tt29_rally_rollout.cpp')
G=course.G
MP=G.MP
DT=1/60
H=MP.HORIZON
RADIUS=.067
EPS=.14
ONE_ROUND=21
FIXED=((9332,1),(4260,3))


def seal():
    d=course.h.finished(BASE,8); rows={c['id']:(c,r) for c,r in zip(d['cards'],d['rows'],strict=True)}
    guards=[]
    for i in (13940,3700,13684,5956):
        _,r=rows[i]
        for o in r['placements']['delivered']:
            j=o['leg']
            if j not in (1,2) or not exact.info(r,j)['answered']:continue
            high=any(o['far_contact']['time']<=n['tick']*DT<(o['near_contact'] or {})['time'] and n.get('robust',0)==2
                     and n['legal_trials'] for n in r['searches'])
            if high:guards.append((i,j))
    if not guards:raise ValueError('Missing robust untouched paid control')
    guard=min(guards,key=lambda ij:digest_json(['tt383 independent natural guard',*ij]))
    assignment=[]
    for (i,j) in (*FIXED,guard):
        c,r=rows[i]; target=exact.info(r,j)
        paid=(i,j)==guard
        if not target['arrival'] or not target['touched'] or target['paid']!=paid or target['answered']!=paid:
            raise ValueError('Different assigned native start')
        assignment.append(dict(id=i,leg=j,card=c,shot=r['shot'],target=target,guard=paid,
                               cap=2*j+3,archived_full_score=[r['score'][s] for s in ('learner','opponent')]))
    src=[Path(__file__),BASE,course.SIX,G.weights(course.SIX),course.PLAN,PAID,NOMINAL_CPP,Path(bridge.__file__),
         Path(sight.__file__),Path(sight.isolated.__file__),Path(MP.__file__),G.COURSE.OPTIC]
    p=dict(cases=assignment,pins={str(f):_hash(f) for f in src},
           design='Single paid/no-stock-plan comparison at the first coherent real search on two formerly touched '
                  'terminal misses from the fixed fresh-six frozen ordinary set. Native scores from the original '
                  'simulator are test outcomes only. Start with current stock public search candidates, not '
                  'historical commands. The actor uses two independently exposed causal estimates, encoders, own '
                  'reference and original calibrated native actuator twin. Fit no weights or target to test outcomes.',
           optimization='At most six seed replays, two 21-probe two-sided derivative batches on one local seed, '
                        'three bounded damped backtracks each, and up to two finalists on both RGB hypotheses. '
                        'Five independent signed joint-rate controls on each of two overlapping smooth pulses. '
                        'The drive signals are clipped and integrated through ordinary native references. Re-solve '
                        'the moving blade-plane crossing or actual modeled local touch on every branch. Optimize '
                        'signed in-plane gap, estimated or actually modeled ball separation, and spatial/velocity '
                        'window from a discrete set of earlier scored public optical effects. No nominal referee '
                        'score or landing predicate participates in the addition.',
           issuance='At most one new move per targeted receive. A nonzero measured direction must improve the '
                    'same coupled residual and produce an inboard actual modeled near separation with usable '
                    'reasonable optical exit on both recent estimates. A prospective nominal referee does not veto '
                    'or authorize a candidate. Return sooner to stock on live selected outbound camera or new '
                    'accepted stock plan. Preserve ordinary paid commands when already supported. Reproduce signed '
                    'prefix and exact delivered ball. Require actual legal landing and actual powered next answer.')
    ROOT.mkdir(exist_ok=True,parents=True)
    if PLAN.exists() and _read(PLAN)!=p:raise ValueError('Changed sealed cases, inputs, or rules')
    if not PLAN.exists():_write(PLAN,p)
    print('TT383 fixed physical roles',[(z['id'],z['leg'],z['guard']) for z in assignment],flush=True)
    return p


def envelope(x):
    seen=set(); ans=[]
    axes=np.array([.22,.22,.17,1.3,1.5,1.4])
    goals=_read(PAID)['goals']
    for z in sorted(goals,key=lambda q:np.linalg.norm((np.asarray(q['incoming'])-x)/axes)):
        ident=z['source']
        if ident in seen:continue
        seen.add(ident)
        ans.append(dict(release=ident, observed_effect=z['observed_outgoing'], observed_incoming=z['incoming']))
        if len(ans)==4:break
    return ans


def open_flight(p,v):
    """Continuous flight margins from observed-model departure, never referee status."""
    # Fixed smooth drag approximation over the first flight. This merely
    # removes backward, short and wide changes from possible practice moves.
    damping=.133*np.clip(np.linalg.norm(v),2.,12.)
    def at(t):
        f=-np.expm1(-damping*t)/damping
        out=p+f*v
        out[2]+=(-9.81/damping)*(t-f)
        return out
    time=np.linspace(.015,1.02,42)
    path=np.asarray([at(t) for t in time]); landing=next((j for j in range(1,len(path)) if path[j-1,2]>TABLE_TOP and path[j,2]<=TABLE_TOP),None)
    cross=next((j for j in range(1,len(path)) if path[j-1,1]<0.<=path[j,1]),None)
    def interp(j,axis,z):
        t=path[j-1]; q=path[j]; w=(z-t[axis])/(q[axis]-t[axis]); return t+w*(q-t)
    apex=float(np.max(path[:,2])); clear=float(interp(cross,1,0.)[2]-NET_TOP-.020) if cross is not None else -.25
    if landing is not None: q=interp(landing,2,TABLE_TOP); lx,ly=q[:2]
    else: lx,ly=path[-1,:2]
    return np.array([lx,ly,clear,apex])


def sphere(enc, trace, ap, contact, f):
    """Read achieved twin motion and recompute crossing at each tested command."""
    tr=trace[np.isfinite(trace[:,0])]
    use=(tr[:,1]<-.75)&(tr[:,1]>-1.83)&(tr[:,2]>.73)&(tr[:,4]<-.55)
    if len(tr)<3 or not use.any():return None
    body=np.asarray([enc.pose(q) for q in tr[:,6:11]]); p=tr[:,:3]; vel=tr[:,3:6]
    c,n=body[:,0],body[:,1]; orij=np.flatnonzero(use)
    gap_=p-c; projection=np.sum(gap_*n,axis=1); sphere_front=.024
    direction=np.sum(vel*n,axis=1)
    both=np.flatnonzero(use[:-1]&use[1:]&(projection[:-1]>=sphere_front)&(projection[1:]<sphere_front))
    closest=int(orij[np.argmin(np.linalg.norm(gap_[orij]-.024*n[orij],axis=1))]); alpha=0.
    if contact:
        timing=float(abs(ap[0])/DT); j=int(np.clip(np.floor(timing),0,len(c)-2));
        xyz=ap[1:4]; center=ap[4:7]; face=ap[7:10].copy(); face*=1. if face[1]>=0 else -1.
        iv=vel[j]; v=f[2:5]; sep=f[5:8]; rad=float(f[8]); near=xyz-center; signed=float(near@face)
    else:
        if len(both):
            j=int(both[0]); alpha=float((projection[j]-sphere_front)/(projection[j]-projection[j+1]))
        else:j=min(closest,len(c)-2)
        timing=j+alpha; xyz=(1-alpha)*p[j]+alpha*p[j+1]; center=(1-alpha)*c[j]+alpha*c[j+1]
        face=(1-alpha)*n[j]+alpha*n[j+1]; face/=np.linalg.norm(face)
        iv=(1-alpha)*vel[j]+alpha*vel[j+1]; sep=xyz
        near=xyz-center; signed=float(near@face); rad=float(np.linalg.norm(near-signed*face))
    tangent=near-signed*face; dc=(c[j+1]-c[j])/DT
    spin=np.cross(face,(n[j+1]-n[j])/DT); surface=dc+np.cross(spin,tangent)
    closure=float((surface-iv)@face)
    if not contact:v=iv+1.64*max(0.,closure)*face
    return dict(contact=bool(contact),clock=timing,actual_model_touch_radius_m=rad,axial_m=signed,
                tangential_m=tangent.tolist(),model_center=center.tolist(),model_normal=face.tolist(),model_surface_mps=surface.tolist(),
                closure_mps=closure,departure=v.tolist(),separation_pos=sep.tolist(),post_flight=open_flight(sep,v).tolist(),
                native_crossing=bool(contact or len(both)))


def score(g, e):
    if g is None:return np.full(12,4.)
    radial=np.asarray(g['tangential_m']); v=np.asarray(g['departure']); lx,ly,clear,_=g['post_flight']
    # Give an interior neighborhood room, but track the direction in which
    # the signed disk gap can be removed. Future ball/referee labels are absent.
    radius=float(np.linalg.norm(radial)); factor=max(0.,radius-.036)/max(.001,radius)
    delta=v-np.asarray(e['observed_effect']); effect=np.sign(delta)*np.maximum(abs(delta)-[.43,.42,.38],0.)
    return np.r_[factor*radial/.052, (np.sign(g['axial_m']-.024)*max(0.,abs(g['axial_m']-.024)-.008))/.059,
                 .50*effect/np.array([1.,1.7,1.35]), max(0.,1.85-v[1])/1.15, max(0.,-.11-v[2])/1.1,
                 max(0.,abs(lx)-.64)/.45, max(0.,abs(ly-.66)-.55)/.6,
                 max(0.,-.014-clear)*1.7]


def credible(g):
    if not g or not g['contact'] or g['actual_model_touch_radius_m']>RADIUS:return False
    lx,ly,clr,_=g['post_flight']; v=g['departure']
    return bool(v[1]>=1.85 and v[2]>=.05 and g['closure_mps']>.65 and abs(lx)<.80 and .06<ly<1.58 and clr>-.046)


def nominal(fork, pack, goals):
    engine=fork.other.engine; f,rot=pack
    engine.latest=f
    class Camera:
        filter=sight.FrozenRotation(rot)
    engine.tracker=Camera(); engine.bounced=bool(f.bounced)
    if not engine.sync():raise ValueError('Missing current public track')
    n=len(goals); x=np.ascontiguousarray(goals,dtype=float)
    short=min(H,x.shape[1]); trace=np.full((n,x.shape[1],17),np.nan); fb=np.zeros((n,9)); approach=np.full((n,19),np.nan)
    # Intentionally discard stock's outcome block. Only its compiled controls,
    # achieved motion and physical contact/departure define TT383's direction.
    rates,_=engine.predict.trajectories(x,MP.AIM,short*DT,feedback=fb,traces=trace,approaches=approach)
    geom=fork.other.geometry
    all_=[]
    for i in range(n):
        a=approach[i]; contact=bool(fb[i,1] and np.isfinite(a[18]) and a[18]==1.)
        all_.append(sphere(geom,trace[i],a,contact,fb[i]))
    return rates[:,:H], all_


def basis(eta):
    t=np.arange(1,H+1,dtype=float); h=np.clip(round(eta/DT),6,H-1)
    mode1=np.sin(np.pi*np.clip(t/(.80*h+1),0.,1.))
    mode2=np.sin(np.pi*np.clip((t-(.34*h))/(.78*h),0.,1.))
    shape=np.c_[mode1,mode2]; shape[abs(shape)<1.e-12]=0.
    return shape


def compile_rates(base, ref, stride, limits, shape, coeff):
    u=np.repeat(base[None,:,:],len(coeff),axis=0)
    u[:,:,:5]+=np.einsum('hb,nbj->nhj',shape,np.asarray(coeff).reshape(-1,2,5))
    u=np.clip(u,-.8,.8); r=np.repeat(np.asarray(ref)[None,:],len(u),axis=0); seq=[]
    for j in range(u.shape[1]):
        r=np.clip(r+stride*u[:,j],*limits); seq.append(r.copy())
    return np.stack(seq,axis=1)


def choose_shot(actor, reference, x, pairs, raw, eta, tick):
    cpu=process_time(); fork=bridge.snapshot(actor); now=pairs[-1]
    a=actor.engine.twin; ids=actor.engine.actuators
    stride=a._joint_increments[ids]*actor.engine.predict.micro; limits=(a._joint_low[ids],a._joint_high[ids])
    trace=[]; targets=envelope(x)
    report=dict(tick=tick,eta_s=eta,public_photos=[p[0].time for p in pairs],modes='ten coupled signed controls',
                public_earned_effects=targets,casts=trace,chosen=None,why=None)
    try:
        st=sorted(raw,key=lambda c:(not c[1],c[0]))
        selected=[]; hashes=set()
        for v in st:
            hh=digest_json(v[2].tolist())
            if hh in hashes:continue
            hashes.add(hh); selected.append(v[2]);
            if len(selected)==6:break
        if not selected:report['why']='no_stock_seed'; return None,report
        seed_u, seed_g=nominal(fork,now,selected)
        def merit(g):return min((float(np.linalg.norm(score(g,e))),i) for i,e in enumerate(targets))
        seed_r=[merit(g) for g in seed_g]; i=min(range(len(seed_r)),key=seed_r.__getitem__)
        report.update(initial=[dict(return_residual=q[0],geometry=p) for q,p in zip(seed_r,seed_g,strict=True)],root=i)
        u=seed_u[i].copy(); z=np.zeros(10); shaped=basis(eta); ort=targets[seed_r[i][1]]
        evals=[]
        def evaluate(coeff):
            paths=compile_rates(u,reference,stride,limits,shaped,coeff)
            rates, features=nominal(fork,now,paths)
            return paths, rates, features
        for repeat in range(2):
            steps=EPS*np.eye(len(z)); params=np.vstack([z,z+steps,z-steps]); params=np.clip(params,-.57,.57)
            p,U,ft=evaluate(params); obj=np.asarray([score(g,ort) for g in ft]); r=obj[0]
            if not np.isfinite(r).all():break
            j=((obj[1:11]-obj[11:21])/(2.*EPS)).T
            sv=np.linalg.svd(j,compute_uv=False)
            mag=float(np.linalg.norm(r));
            if not sv.size or sv[0]<1.e-7 or not np.isfinite(sv).all():
                trace.append(dict(singular=sv.tolist(),why='no_local_achieved_authority',geometry=ft[0]));break
            dz=-np.linalg.solve(j.T@j+.28**2*np.eye(10),j.T@r)
            dz*=min(1.,.44/max(.01,float(max(abs(dz))))); cand=np.clip(z+np.array([1.,.56,.28])[:,None]*dz,-.57,.57)
            pp,UU,ff=evaluate(cand); loss=[float(np.linalg.norm(score(g,ort))) for g in ff]
            trace.append(dict(singular=sv.tolist(),zero_fit=ft[0],before=mag,
                              separate_signed_motor_response=[list(f['departure']) if f else None for f in ft],
                              modeled_crossing_clocks=[f['clock'] if f else None for f in ft],
                              after=loss,backtrack=[dict(coeff=c.tolist(),geometry=f) for c,f in zip(cand,ff,strict=True)]))
            for kk, err in enumerate(loss):
                if err<.90*seed_r[i][0] and credible(ff[kk]):
                    evals.append((err,pp[kk],UU[kk],ff[kk],cand[kk]))
            ix=int(np.argmin(loss))
            if loss[ix]>.966*mag:break
            z=cand[ix]
        report['nominal_credible']=len(evals)
        report['screened_paths']=len(selected)+sum(ONE_ROUND+(3 if 'after' in t else 0) for t in trace)
        if not evals:report['why']='no_coupled_actual_model_contact_and_departure';return None,report
        finalists=sorted(evals,key=lambda v:v[0])[:2]
        report['screened_paths']+=len(finalists)
        _, confirm=nominal(fork,pairs[0],[g[1] for g in finalists]);
        report['confirmed_comparisons']=[dict(current=d[3],previous=o) for d,o in zip(finalists,confirm,strict=True)]
        for k, g in enumerate(confirm):
            if not credible(g):continue
            err,p,issued,f,z=finalists[k]
            if np.linalg.norm(score(g,ort)-score(f,ort))>.93 or abs(g['clock']-f['clock'])>2.5:continue
            if float(np.sqrt(np.mean((issued-u)**2)))<.032:continue
            report.update(chosen=k,params=z.tolist(),selected_geometry=f,selected_cost=err,
                          rms_rate_change=float(np.sqrt(np.mean((issued-u)**2))))
            return p,report
        report['why']='contradicted_by_earlier_causal_optical_hypothesis';return None,report
    finally:
        report['added_cpu_s']=process_time()-cpu; fork.close()


class Shooting:
    def __init__(self,p,j):
        self.p=p; self.scope_leg=j; self.count=0; self.offset=0; self.pack=deque(maxlen=2)
        self.used=False;self.trace=[];self.motion=None;self.at=None;self.issued=[];self.guard=None

    def reward(self,j):
        self.count=j; self.offset=len(self.p.notes)

    def move(self,k,eye,x,q,ref,base,stock_step):
        sight.hypotheses(eye,k,self.pack)
        initial=len(self.p.notes); seeds=[]
        old=self.p.trial
        def collect(paths,**kw):
            w=old(paths,**kw)
            for g,f in zip(paths,w[4],strict=True):
                if np.isfinite(f[0]):seeds.append((float(f[0]),bool(f[1]),np.asarray(g).copy()))
            return w
        same=self.count==self.scope_leg
        if same and not self.used:
            with patch.object(self.p,'trial',collect):selected=stock_step(k,eye,x,q,ref,base)
        else:selected=stock_step(k,eye,x,q,ref,base)
        accepted=any(z.get('legal_trials') or z.get('chosen') for z in self.p.notes[self.offset:])
        if same and accepted and self.guard is None:self.guard=k
        if self.motion is not None:
            j=k-self.at
            if not same or accepted or j>=len(self.motion) or (x is not None and x[4]>.9):self.motion=None
        if (same and not self.used and not accepted and seeds and len(self.p.notes)>initial):
            stable,eta=bridge.coherent(k,self.pack,x)
            if stable:
                self.used=True
                shot,ledger=choose_shot(self.p,ref,x,list(self.pack),seeds,eta,k)
                self.trace.append(ledger)
                if shot is not None:self.motion,self.at=shot,k
        if self.motion is None:return selected
        alternative=self.motion[k-self.at].copy()
        self.issued.append(dict(k=k,proposed_reference=alternative.tolist(),ordinary_reference=selected.tolist()))
        return alternative


def run_one(case):
    i,j=case['id'],case['leg']; root=ROOT/f'{i}.json.gz'; plan=ROOT/f'{i}-plan.json'
    original=next(r for r in _read(BASE)['rows'] if r['shot']['id']==i)
    setup=dict(assessment=[case['card']],shots={str(i):case['shot']},cap=case['cap'],parent=_hash(PLAN))
    if not plan.exists():_write(plan,setup)
    elif _read(plan)!=setup:raise ValueError('Bad sealed case assignment')
    main=MP.play
    def instrument(*a,**kw):
        arena, p=a[0],a[10]; shooter=Shooting(p,j); step,exchange=p.step,arena.exchange
        def control(*s):return shooter.move(*s,stock_step=step)
        def world(*b,**k):
            got=exchange(*b,**k)
            if any(r['kind']=='legal_return' and r['side']==1 for r in got[-1]['events']):
                n=course.h.old.base.native.audit(arena.events,opening_side=1)['learner']
                if n!=shooter.count:shooter.reward(n)
            return got
        with patch.object(p,'step',control),patch.object(arena,'exchange',world):data=main(*a,**kw)
        target=exact.info(data,j)
        diff=next((k for k,(u,v) in enumerate(zip(original['actions'],data['actions'])) if u!=v),None)
        edge=diff if diff is not None else len(data['actions'])
        native=lambda rr:digest_json([v for v in rr['events'] if v['time']<=edge*DT+1.e-8])
        if (native(original)!=native(data) or target['arrival']!=case['target']['arrival'] or
            original['memory']['before']!=data['memory']['before'] or
            (diff is not None and not shooter.issued)):
            raise ValueError('Bad physical comparison or unsafe baseline change')
        if case['guard'] and (diff is not None or not target['answered']):raise ValueError('Lost protected actual paid command')
        data['tt383']=dict(target=target,exact_incoming=True,signed_first_change=diff,guard_clock=shooter.guard,
                           search=shooter.trace,assigned_actual_requests=shooter.issued,
                           stock_unmodified=diff is None)
        return data
    if not root.exists():
        with (patch.object(MP,'play',instrument),patch.object(MP,'measured_launches',lambda _:{i:case['shot']}),
              patch.object(G,'checked',lambda:setup),patch.object(G,'CAP',case['cap']),patch.object(G,'FORKS',()),
              patch.object(G.active,'Trace',course.h.HighTrace),course.h.old.base.native.driver.enabled()):
            G.evaluate(role='tt383',plan=plan,path=root,source=course.SIX,draw_count=1,live=False)
    d=course.h.finished(root,1)['rows'][0]; r=d['tt383']
    print('TT383 actual',i,j,'guards',r['guard_clock'],'first',r['signed_first_change'],
          'paid',r['target']['paid'],'powered',r['target']['answered'],
          'search',[(s['tick'],s['why'],round(s['added_cpu_s'],3)) for s in r['search']],flush=True)
    return dict(id=i,leg=j,ordinary=case['target'],assignment_guard=case['guard'],physical_sha256=_hash(root),
                native_score=[d['score'][q] for q in ('learner','opponent')],cpu_s=d['runtime_cpu_s'],**r)


def run():
    p=seal(); out=[]
    for v in p['cases']:
        out.append(run_one(v)); _write(RESULT,dict(protocol=_hash(PLAN),rows=out,complete=len(out)==len(p['cases'])))
    return out


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__);cli.add_argument('stage',choices=('seal','run'))
    seal() if cli.parse_args().stage=='seal' else run()
