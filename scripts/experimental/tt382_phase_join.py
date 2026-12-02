"""One constrained bridge into a paid measured phase, with the late reference tape unchanged."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, minimize

from . import (tt344_endpoint_mpc as identified, tt344_forward_control as dynamics,
               tt346_earned_motion_family as clips, tt369_rejected_proposals as old,
               tt380_phase_alias as evidence)
from .tt19_view_full_game import digest_json
from .tt356_surprise_report import first_diff
from .tt39_turn_time import turn_time
from .tt4_transfer_trial import _hash, _read, _write

ROOT=Path('artifacts/tt382_phase_join')
PLAN=ROOT/'protocol.json'
G,h=old.G,old.h
DT=h.DT
H=6
FIVE=slice(0,5)
CASES=((5612,6),(11804,0),(6604,8))
MAX_CLOCK_DELTA=3.5
EARLY_Y=-1.05
ROLE='ordinary-live'


def phase_sources():
    doc=_read(evidence.SOURCE/(ROLE+'.json.gz'));pool=[]; files=[]
    fit_ids={v['id'] for v in identified.checked()['train']}
    for r in doc['rows']:
        p=Path(r['tt340_public']['path']);d=_read(p);files.append(p)
        if _hash(p)!=r['tt340_public']['sha256'] or d['physical_command_sha256']!=digest_json(r['actions']):
            raise ValueError('Donor does not match the issuing public controller and physical receipt')
        for interval in clips.intervals(d):
            end=interval['observed_exit']
            if not interval['clip_support']:continue
            clock=turn_time([(k,x) for k,x,*_ in d['controls'][interval['gate']-6:end+14]])
            if clock is None:continue
            earlier=[(t,x) for t,x,*_ in d['controls'][interval['gate']-6:end] if t<=clock-2 and x is not None and x[4]<-.9]
            if len(earlier)<3:continue
            depth=float(np.median([x[1]+(clock-k)*DT*x[4] for k,x in earlier[-3:]]))
            for note in r['searches']:
                t=note['tick']
                if not interval['gate']-6<=t<=clock-H-3 or t+G.MP.HORIZON>=len(d['controls']):continue
                x=d['controls'][t][1]
                if x is None or not EARLY_Y<x[1]<-.49:continue
                contact_delta=(depth-x[1])/x[4]/DT
                if not H+3<=contact_delta<=G.MP.HORIZON or abs(contact_delta-(clock-t))>MAX_CLOCK_DELTA:continue
                pool.append(dict(id=d['release'],leg=interval['leg'],start=t,turn=float(clock),turn_depth=depth,f=str(p)))
    return doc,pool,files,fit_ids


def seal():
    if PLAN.exists():
        p=_read(PLAN)
        if any(_hash(Path(k))!=v for k,v in p['pins'].items()):raise ValueError('Unchanged TT382 inputs are required')
        return p
    donors,pool,files,fit_ids=phase_sources(); d=h.finished(old.STOCK,old.incumbent.N); wanted=dict(CASES); fixed=[]; controls=[]
    seen={(x['id'],x['leg']) for x in _read(old.PLAN)['cases']}
    for c,r in zip(d['cards'],d['rows'],strict=True):
        by={q['leg']:q for q in r['placements']['delivered']}
        for j,z in by.items():
            if c['id'] in fit_ids or c['id'] in {v['id'] for v in pool} or (c['id'],j) in seen:continue
            stop=z['near_contact']['time']/DT if z['near_contact'] else len(r['actions'])
            notes=[s for s in r['searches'] if z['far_contact']['step']<=s['tick']<stop]
            if len(notes)<2 or notes[1]['legal_trials'] or not EARLY_Y<notes[1]['p'][1]:continue
            target=c['id'] in wanted and wanted[c['id']]==j
            paid=bool(z['near_landed'] and j+1 in by and any(s.get('robust')==2 for s in notes[2:]))
            if target and (z['near_contact'] or z['near_landed'] or any(s['legal_trials'] for s in notes)):
                raise ValueError('Declared no-candidate stock deficit changed')
            q=dict(id=c['id'],leg=j,card=c,shot=r['shot'],note=notes[1],cap=2*j+3,arrival=h.arrival(r['events'],z),
                   stratum='previously_untouched_all_zero' if target else 'already_paid_weak_early_then_robust')
            if target:fixed.append(q)
            elif paid and c['id'] not in wanted:controls.append(q)
    if len(fixed)!=len(CASES) or not controls or len({v['id'] for v in pool})<3:
        raise ValueError('Not enough prospectively designated independent receipts or learned phases')
    paid=min(controls,key=lambda v:sha256(('tt382|paid|'+v['arrival']).encode()).hexdigest());fixed.append(paid)
    pins=[old.STOCK,old.G.weights(old.STOCK),old.PLAN,old.incumbent.HIGH,old.G.weights(old.incumbent.HIGH),
          evidence.ROOT/'protocol.json',evidence.SOURCE/(ROLE+'.json.gz'),*files,identified.PLAN,identified.FIT,
          Path(__file__),Path(dynamics.__file__),Path(G.MP.__file__),Path(h.OP.__file__),G.COURSE.OPTIC]
    p=dict(schema='tt382-public-early-dynamic-join-unwarped-paid-tail',pins={str(f):_hash(f) for f in pins},
           donors=pool,cases=fixed,paid_controls_eligible=len(controls),bridge_ticks=H,
           trial='Capture the normal exact measured second stock search on each of three previously unperturbed TT364 '
                 'no-contact receipts and one deterministic weak-early (later robust paid+answered) control from another release. '
                 'Both bridge variants use one same achieved TT340 paid+powered donor, selected only from public stock query, '
                 'observed directly opposite rate, depth lead to archived optical deflection, and feasible absolute reference join. '
                 'Both learned transition models have the same current (q,dq,reference,last issued) and choose a bounded '
                 'six-clock prefix with exact absolute donor target at handoff. Only the aware objective matches the '
                 'achieved signed donor encoder-rate target. Preserve the exact donor reference tail and the original clock. '
                 'Evaluate both via unchanged long stock nominal physics and report even a rejected family. Physical '
                 'diagnostic is at most one independently qualified join for each role per fixed release, never replace a '
                 'currently accepted nominal legal stroke, no edited plant or future input, score real same ball and far answer.',
           gate='No widening if support is absent. Require nearest compared normalized stock distance <= .90, rate RMS gap '
                '>= .75 with opposed motion in the largest discrepancy, predicted lead matches actual donor deﬂection '
                'within 3.5 clocks, and exact reference terminal feasible. Candidate predictions must have position RMS '
                'error <= .065 rad in both and aware no worse by .018 rad, aware rate RMS improves >= .20 rad/s. '
                'No claim from model-only outcomes. Novel answered payment vs blind and stock plus the weak-early paid control retained.')
    ROOT.mkdir(exist_ok=True,parents=True);_write(PLAN,p)
    print('TT382 fixed',[(v['id'],v['leg'],v['note']['tick']) for v in fixed],len(pool),'donor phases',flush=True)
    return p


def prefix(w, q, v, r, l, target_q, target_v, ready, stride, lo, hi, donor_ref, aware):
    """Both fits start in the same measured state. Equality preserves the issued tail."""
    free,M=dynamics.response(w,q,v,r,l,ready,stride,H); D=np.eye(H);D[1:,:-1]-=np.eye(H-1)
    A=np.tril(np.ones((H,H))); u=[]
    for i in range(5):
        total=(donor_ref[i]-r[i])/stride[i]
        if abs(total)>H*.8+1e-12:return None
        energy=np.eye(H)*.24; smooth=D*.32
        target=np.array([target_q[i],target_v[i]]); scale=np.array([.04,.70])
        take=slice(None) if aware else slice(0,1)
        X=np.r_[(M[i]/scale[:,None])[take],energy,smooth]
        shift=np.zeros(H);shift[0]=l[i]*.32
        Y=np.r_[((target-free[i])/scale)[take],np.zeros(H),shift]; S=X.T@X;T=X.T@Y
        cap=Bounds(np.full(H,-.8),np.full(H,.8))
        path=LinearConstraint(A[:-1]*stride[i],lo[i]-r[i],hi[i]-r[i]);end=LinearConstraint(np.ones((1,H)),total,total)
        out=minimize(lambda z:float(.5*z@S@z-z@T),np.full(H,total/H),jac=lambda z:S@z-T,
                     method='SLSQP',bounds=cap,constraints=[path,end],options=dict(ftol=1e-9,maxiter=20))
        landed=r[i]+stride[i]*(A@out.x)
        if not np.all(np.isfinite(landed)) or abs(landed[-1]-donor_ref[i])>1e-9 or np.any(landed<lo[i]-1e-9) or np.any(landed>hi[i]+1e-9):return None
        u.append(out.x)
    u=np.array(u).T; p,s=dynamics.forecast(w,q,v,r,l,u,ready,stride,lo,hi)
    rr=np.r_[r[None],r+np.cumsum(u,axis=0)*stride][1:];rr[-1]=donor_ref
    return rr,p,s


def rms(x):return float(np.sqrt(np.mean(np.asarray(x)**2)))


def propose(p,w,observed,ready,stride,lo,hi):
    t,x,q,ref,v,cmd=observed;query=G.MP.query(x,q,ref);near=[];sources={};counts=[]
    for z in p['donors']:
        if z['f'] not in sources:sources[z['f']]=_read(Path(z['f']))['controls']
        data=sources[z['f']]; k=z['start']; sx,sq,sr=np.asarray(data[k][1]),np.asarray(data[k][2]),np.asarray(data[k][4]);sv=(sq-np.asarray(data[k-1][2]))/DT
        d=float(np.linalg.norm(query-G.MP.query(sx,sq,sr)));distance=rms((sv-v)[FIVE]); j=int(np.argmax(abs((sv-v)[FIVE])))
        lead=(z['turn_depth']-x[1])/x[4]/DT;phase=abs(lead-(z['turn']-k))
        pred=dict(donor=z,distance=d,signed_rms=distance,opposed_axis=j,rate_rad_s=[float(v[j]),float(sv[j])],
                  phase_error_ticks=float(phase),lead=float(lead));counts.append(pred)
        if not (d<=evidence.QUERY_LIMIT and distance>=evidence.RATE_GAP and v[j]*sv[j]<0 and
                abs(v[j])>.25 and abs(sv[j])>.25 and phase<=MAX_CLOCK_DELTA and H+3<=lead<=G.MP.HORIZON):continue
        near.append((d,z['id'],k,z,data,pred))
    for _,_,k,z,data,pred in sorted(near,key=lambda q:q[:3]):
        refs=np.asarray([d[4] for d in data[k+1:k+G.MP.HORIZON+1]]); donor_ref=refs[H-1]; g=np.asarray(data[k+H][2]); rate=(g-np.asarray(data[k+H-1][2]))/DT
        a={}; packs={}
        if abs(donor_ref[5]-ref[5])>1e-7 or not np.allclose(ref[5],refs[:,5],rtol=0,atol=1e-7):continue
        for name in ('blind','rate'):
            out=prefix(w,q[FIVE],v[FIVE],ref[FIVE],cmd[FIVE],g[FIVE],rate[FIVE],ready[FIVE],stride[FIVE],lo[FIVE],hi[FIVE],
                       donor_ref[FIVE],aware=name=='rate')
            if out is None:break
            pre,newq,newv=out;goals=refs.copy();goals[:H,:5]=pre
            if not np.array_equal(goals[H-1:],refs[H-1:]):raise ValueError('Late proved reference shape or time was changed')
            packs[name]=goals;a[name]=dict(q=newq.tolist(),rate=newv.tolist(),accuracy=[rms(newq-g[FIVE]),rms(newv-rate[FIVE])])
        if len(a)!=2:continue
        b,s=a['blind']['accuracy'],a['rate']['accuracy']
        pred.update(predict=a,donor_endpoint=[g.tolist(),rate.tolist()],identical_tail_hash=digest_json(refs[H-1:].tolist()))
        if max(b[0],s[0])>.065 or s[0]-b[0]>.018 or b[1]-s[1]<.20:continue
        return packs,pred,counts
    return {},None,counts


def attempt(p,case,role):
    i,j=case['id'],case['leg']; f=ROOT/(f'{i}-{j}-{role}.json.gz');plan=f.with_name(f'{i}-{j}-plan.json')
    setup=dict(assessment=[case['card']],shots={str(i):case['shot']},cap=case['cap'],protocol=_hash(PLAN))
    if plan.exists() and _read(plan)!=setup:raise ValueError('Receive assignments moved')
    if not plan.exists():_write(plan,setup)
    stock=next(r for r in _read(old.STOCK)['rows'] if r['shot']['id']==i); tick0=case['note']['tick']; orig=G.MP.play
    with np.load(identified.FIT) as a:w=np.array(a['all'])
    def play(*args,**kwargs):
        actor=args[10];seek=actor.search;step=actor.step;stride,lo,hi,ready=map(np.asarray,args[3:7]); prev=None;last=None
        diagnostic={}; active=False; elapsed=[]
        def search(t,x,q,ref,base):
            nonlocal active
            if active:return
            seek(t,x,q,ref,base)
            if t!=tick0:return
            note=actor.notes[-1]
            if prev is None or last is None or note!=case['note'] or note['legal_trials']:
                raise ValueError('Actual observation was not the assigned zero-legal public search')
            a=process_time();v=(q-prev)/DT
            options,picked,considered=propose(p,w,(t,x,q,ref,v,last),ready,stride,lo,hi); predicted={}
            for k,goals in options.items():
                loss,legal,_,_,feedback=actor.trial([goals],long=True)
                predicted[k]=dict(cost=float(loss[0]),legal=bool(legal[0]),contact=bool(feedback[0,1]>0),
                                  separation=float(feedback[0,0]),outgoing_y=float(feedback[0,3]))
                if legal[0]:predicted[k]['robust']=int(actor.uncertainty([goals],loss)[0][0]);
            diagnostic.update(tick=t,camera=x.tolist(),q=q.tolist(),rate=v.tolist(),ref=ref.tolist(),match=picked,
                              candidates_considered=considered,stock_score=predicted,started=False,compute_cpu_s=process_time()-a)
            if role!='shadow' and role in options:
                actor.best=options[role];actor.tick=t;actor.lease=len(options[role]);active=True
                diagnostic.update(started=True,goals=actor.best.tolist())
        def adapt(t,eye,x,q,ref,b):
            nonlocal active,prev,last
            if active and (t>=tick0+G.MP.HORIZON or (x is not None and x[4]>.9)):
                active=False;actor.best=None
            if t==tick0+H and diagnostic.get('started'):
                g,v=map(np.asarray,diagnostic['match']['donor_endpoint']); arrived=(q-prev)/DT
                diagnostic['real_join']=dict(q=q.tolist(),rate=arrived.tolist(),ref=ref.tolist(),
                    error_rms=[rms((q-g)[FIVE]),rms((arrived-v)[FIVE])])
            target=step(t,eye,x,q,ref,b)
            clipped=np.clip(target,lo,hi);last=np.clip((clipped-ref)/stride,-.8,.8);prev=q.copy()
            if active:elapsed.append(t)
            return target
        with patch.object(actor,'step',adapt),patch.object(actor,'search',search):r=orig(*args,**kwargs)
        r['tt382']=dict(diagnostic,role=role,bridge_owned_controls=elapsed)
        return r
    def shots(path):
        if Path(path)!=G.FEEDS:raise ValueError('Unexpected release stream')
        return {i:case['shot']}
    with (patch.object(G,'checked',lambda:setup),patch.object(G,'CAP',case['cap']),patch.object(G,'FORKS',()),
          patch.object(G.MP,'measured_launches',shots),patch.object(G.MP,'play',play),
          patch.object(G.active,'Trace',h.HighTrace),h.old.base.native.driver.enabled()):
        G.evaluate(role='tt382-'+role,plan=plan,path=f,source=old.incumbent.HIGH,draw_count=1)
    d=h.finished(f,1);out=d['rows'][0];before=old.incumbent.exact.info(stock,j); now=old.incumbent.exact.info(out,j)
    diag=out['tt382'];change=first_diff(stock,out)
    if (diag.get('tick')!=tick0 or out['actions'][:tick0]!=stock['actions'][:tick0] or
        before['arrival']!=now['arrival'] or now['arrival']!=case['arrival'] or (change is not None and change<tick0)):
        raise ValueError('Recorded physical exact input or complete prior stock controls did not match')
    if not diag['started'] and (stock['events'][:len(out['events'])]!=out['events'] or before!=now):
        raise ValueError('Unchanged score and event path must remain on native observer-only role')
    result=dict(id=i,leg=j,role=role,diagnostic=diag,original=before,actual=now,first_control_difference=change,
                tape_sha256=_hash(f),f=str(f))
    print('TT382',i,j,role,'match',bool(diag['match']),diag.get('stock_score'),now['paid'],now['answered'],flush=True)
    return result


def run(role):
    p=seal(); report=ROOT/(role+'-results.json'); prior=[]
    if role!='shadow':
        shadow=_read(ROOT/'shadow-results.json')
        if shadow['plan']!=_hash(PLAN) or len(shadow['rows'])!=len(p['cases']):raise ValueError('Unfinished stock diagnostic')
        prior=shadow['rows']
        if not any(v['diagnostic']['match'] and not v['original']['paid'] for v in prior):
            raise ValueError('No qualified candidate on the preassigned no-legal receipts')
    rows=[]
    for k,c in enumerate(p['cases']):
        a=attempt(p,c,role)
        if prior and a['diagnostic']['match']!=prior[k]['diagnostic']['match']:raise ValueError('Treatment saw different public dynamic support')
        rows.append(a);_write(report,dict(plan=_hash(PLAN),rows=rows,complete=len(rows)==len(p['cases'])))


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__);cli.add_argument('stage',choices=('seal','shadow','blind','rate'));s=cli.parse_args().stage
    seal() if s=='seal' else run(s)
