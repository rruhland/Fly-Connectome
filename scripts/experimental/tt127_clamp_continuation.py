"""Walk earned table-tennis motions through supported translations of one clamp."""

import argparse
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.stats import qmc

from . import tt72_retarget_trajectory as donor
from . import tt77_centered_impulse as impulse
from .tt19_view_full_game import digest_json
from .tt29_rally_physics import NOMINAL_NO_LOAD, Rollout
from .tt4_transfer_trial import _hash, _read, _write

lateral,mpc,qual,tape=donor.lateral,donor.mpc,donor.qual,donor.tape
ROOT=Path('artifacts/tt127_clamp_continuation')
PLAN=ROOT/'protocol.json'
PREFLIGHT=ROOT/'preflight.json.gz'
TRAIN=ROOT/'walk.json.gz'
ASSAY=ROOT/'walk.protocol.json'
WITNESS=ROOT/'center-witnesses.json.gz'
OFFSETS=(.12,.09,.06,.03,0.)
IDS=donor.IDS
WALK_IDS=(9254,8831)
NATIVE_BATCH=40
ACTUAL=3
DT=donor.DT
ZERO=donor.ZERO


def contract():
    ROOT.mkdir(parents=True,exist_ok=True)
    d=dict(schema='earned-clamp-continuation-1',offsets_m=list(OFFSETS),releases=list(IDS),
           source_sha256={str(p):_hash(p) for p in (donor.DONORS,lateral.GEOMETRY,lateral.DEVELOPMENT)},
           preflight=dict(contact_frames=[-2,0,2],sign_preserving_blade_roll_degrees=[0,90,-90],
                          reference_lead_ticks=8,forward_allowance_m_s=.35),
           gate='Only carry a physically scored, answered, CAD-clear interior tape. Compare with equal total '
                'target-body multimodal searches starting from the original donor. Only repeated original '
                'centered-clamp physical scores can open any RGB stock qualification. This cheap setup '
                'does not infer impossibility from a local clock/pose branch or count a simulated proxy as a return.')
    if not PLAN.exists():_write(PLAN,d)
    if _read(PLAN)!=d:raise ValueError('Changed archived teacher or clamp course')
    return d


@contextmanager
def stage_mount(dx):
    if dx not in OFFSETS:raise ValueError('Invalid commissioned walking stage')
    with patch.object(lateral,'OFFSETS',OFFSETS),lateral.slid(dx):
        yield


def geometry(ready):
    commissioning={}; reference=None; identity=None
    for dx in OFFSETS[::-1]:
        with stage_mount(dx),mpc.centered(ready[0.]):
            a=mpc.arena(width=64,height=48,detail='cad')
            try:
                model=lateral.fixture.identity(a.model,'stock')
                if identity is None:identity=model
                if any(not np.array_equal(v,model[k]) for k,v in identity.items()):
                    raise ValueError('An intermediate stage changed the arm, table, brakes or sensors')
                support=lateral.fixture.support_check(a,'stock')
                if not support['safe']:raise ValueError('Intermediate mount does not seat safely')
                ik=donor.FullPose(a)
                if reference is None: reference=ik.frame(np.asarray(ready[0.])[:5])
                q0=(1-dx/.12)*np.asarray(ready[0.])+dx/.12*np.asarray(ready[.12])
                if dx in ready:
                    q=np.asarray(ready[dx])
                else:
                    qfit,_=ik.fit_frame(*reference,q0[:5],n=32)
                    q=np.r_[qfit,q0[5]]
                p,R=ik.frame(q[:5])
                guard=lateral.fixture.Reach(a,q,q)
                if not guard.clear(q[:5]) or np.linalg.norm(p-reference[0])>.030:
                    raise ValueError(f'Invalid intermediate geometric ready at {dx}: {p-reference[0]}')
                commissioning[str(dx)]=dict(dx=dx,ready=q.tolist(),support=support,center=p.tolist(),
                    center_error_m=float(np.linalg.norm(p-reference[0])),
                    signed_normal_deg=float(np.rad2deg(np.arccos(np.clip(R[:,2]@reference[1][:,2],-1.,1.)))))
            finally:a.close()
    return commissioning


def raw_state(a,c,old,anchor,controls,clock):
    tape.setup(a,c,old,anchor)
    for u in controls[:clock]:
        _,_,end,cap,_=a.exchange(u,mpc.FAR_COMMAND)
        if end or cap:break
    if a.steps!=clock:raise ValueError('Nominal geometric reference sample missing')
    return donor.blade(a)


def up_at_forward(jy,jz,lo,hi,floor):
    """Maximize lift under a one-row linear constraint and independent boxes."""
    rate=np.where(jz>=0.,hi,lo)
    edge=np.where(jy>=0.,hi,lo)
    need=floor-jy@rate
    change=edge-rate
    gain=jy*change
    cost=-jz*change
    for i in sorted(np.flatnonzero(gain>1e-10),key=lambda i:cost[i]/gain[i]):
        if need<=1e-10:break
        use=min(1.,need/gain[i]);rate[i]+=use*change[i];need-=use*gain[i]
    return float(jz@rate) if need<=1e-10 else None


def pose_report(ik,q,target,ball_location):
    p=np.asarray(target['p']); R=np.asarray(target['R']); t=np.asarray(target['twist'])
    center,_,J,W=ik.frame(q,True)
    G=J+np.cross(W.T,np.asarray(ball_location)-center).T
    patch=t[3:]+np.cross(t[:3],np.asarray(ball_location)-p)
    lim=np.broadcast_to(NOMINAL_NO_LOAD,(5,))
    lo,hi=-lim.copy(),lim.copy()
    lo[q<ik.low+.001]=0.
    hi[q>ik.high-.001]=0.
    # Permissive and local. Independent no-load joint rates, generous lateral
    # freedom and a credited forward patch speed floor. This is NOT a global bound.
    uplift=up_at_forward(G[1],G[2],lo,hi,patch[1]-.35)
    error=ik.errors(q,p,R,t)
    return dict(q=q.tolist(),center_error_m=error[0],signed_normal_error_deg=error[1],
                frame_error_deg=error[2],twist_error_m_s=error[3],twist_error_rad_s=error[4],
                donor_patch_velocity_m_s=patch.tolist(),
                optimistic_max_up_m_s=uplift,
                wrist_limit=bool(min(q[3]-ik.low[3],ik.high[3]-q[3])<.003),
                fit_forward_min_m_s=float(patch[1]-.35))


def local_reach(a,teacher,reference_state,ready):
    ik=donor.FullPose(a)
    impact=teacher['impact']
    clock=impact['time']/DT
    reference=np.asarray(reference_state['ref'])[:5]
    axes=a._arm_ids[1][2][:5]
    travel=a._joint_increments[axes]*(DT/a.model.opt.timestep)*.8*8
    box=(np.maximum(ik.low,reference-travel),np.minimum(ik.high,reference+travel))
    rows=[]
    for phase in (-2,0,2):
        aligned=min(teacher['capture'],key=lambda z:abs(z['time']-(clock+phase)*DT)) if phase else impact
        for roll in (0,90,-90):
            R=np.asarray(aligned['R']) @ Rotation.from_euler('z',roll,degrees=True).as_matrix()
            target=dict(aligned,R=R)
            starters=[np.asarray(aligned['q'])[:5],np.asarray(ready)[:5]]
            def fit(bounds):
                q=[ik.fit_frame(np.asarray(target['p']),R,start,bounds=bounds,n=25) for start in starters]
                return min(q,key=lambda w:w[1])[0]
            rows.append(dict(ticks=phase,phase_deg=roll,
                             free=pose_report(ik,fit(None),target,impact['location']),
                             reference_box=pose_report(ik,fit(box),target,impact['location'])))
    return rows


def preflight():
    contract()
    ready,index=donor.receipt()
    archive=_read(donor.DONORS)
    if not archive['complete']:raise ValueError('Incomplete earned trajectory archive')
    keep=_read(PREFLIGHT) if PREFLIGHT.exists() else dict(protocol=_hash(PLAN),rows=[],complete=False)
    if keep['protocol']!=_hash(PLAN):raise ValueError('Changed walking-clamp preflight')
    if 'geometry' not in keep:
        keep['geometry']=geometry(ready)
        _write(PREFLIGHT,keep)
    with lateral.fixture.school.enabled(cameras=False):
        for dx in OFFSETS:
            need=[s for s in archive['rows'] if (dx,s['case']['id']) not in {
                (r['dx'],r['id']) for r in keep['rows']}]
            if not need:continue
            q=keep['geometry'][str(dx)]['ready']
            with stage_mount(dx),mpc.centered(q):
                a=mpc.arena(width=64,height=48)
                cad=mpc.arena(width=64,height=48,detail='cad')
                clear=qual.GripClearance(cad.model,stock=True)
                try:
                    for s in need:
                        ident=s['case']['id']
                        c,old,anchor=qual.get(_read(Path(s['case']['source'])),s['case'])
                        entry=index[ident,.12]
                        ref=next(t for t in entry['motion']['physical'] if qual.received(t,True))
                        raw=tape.matched_motion(a,c,old,anchor,ref['commands']+[ZERO]*155,clear)
                        if not raw['same'] or not donor.first_ball(raw,ref['placements']['delivered'][0]):
                            raise ValueError('Translate changed the incoming rather than the receiving arm')
                        if dx==.12 and digest_json(raw['events'])!=s['event_sha256']:
                            raise ValueError('Original donor did not reproduce')
                        clock=int(np.floor(s['impact']['time']/DT))-8
                        sample=raw_state(a,c,old,anchor,ref['commands'],clock)
                        fits=local_reach(a,s,sample,q)
                        keep['rows'].append(dict(dx=dx,id=ident,clock=clock,replay=raw,
                                                 reference_sample=sample,fits=fits))
                        keep['complete']=len(keep['rows'])==len(OFFSETS)*len(IDS)
                        _write(PREFLIGHT,keep)
                        r=raw['contact']
                        print(f'offset {dx:.2f} id {ident} legal {raw["landed"]} answer {raw["answered"]} '
                              f'radius {None if r is None else round(r["radial_m"]*1000.,2)} '
                              f'min fit mm {round(1000.*min(f["free"]["center_error_m"] for f in fits),2)}',flush=True)
                finally:a.close();cad.close()


def impression(a,c,old,anchor,paid):
    """Acquire the world motion from the already physically credited command tape."""
    tape.setup(a,c,old,anchor)
    hit=a._racket_contact
    notes=[]
    def record(side,point,incoming):
        if side==1 and abs(a.data.time-paid['contact']['time_s'])<1e-8:
            notes.append(dict(**donor.blade(a),location=np.asarray(point).tolist()))
        return hit(side,point,incoming)
    with patch.object(a,'_racket_contact',record):
        for u in paid['commands']:
            _,_,end,cap,_=a.exchange(u,mpc.FAR_COMMAND)
            if end or cap or a.rival_returns>=2:break
    if len(notes)!=1 or digest_json(a.events)!=digest_json(paid['events']):
        raise ValueError('A proposed continuation teacher was not a repeatable paid tape')
    return notes[0]


def preparation_bases(a,source,fork):
    snap=source['impact']; when=snap['time']/DT-fork
    ik=donor.FullPose(a)
    replay=impulse.refs(a,source['paid']['commands'],fork,108)
    elapsed=np.arange(len(replay))
    result=[dict(ref=replay,at=when,kind='unaltered-command-shape')]
    early=impulse.smooth((elapsed-when+25.)/18.)*(1.-impulse.smooth((elapsed-when-8.)/12.))
    swing=impulse.smooth((elapsed-when+14.)/11.)*(1.-impulse.smooth((elapsed-when-5.)/12.))
    T=np.asarray(snap['twist']); R=np.asarray(snap['R']); p=np.asarray(snap['p'])
    q0=np.asarray(snap['q'])[:5]
    ready_delta=a.joints[:5]-np.asarray(source['ready'])[:5]
    for roll in (0.,90.,-90.):
        frame=R @ Rotation.from_euler('z',roll,degrees=True).as_matrix()
        q,_=ik.fit_frame(p,frame,q0,n=32)
        offset=np.clip(q-q0-ready_delta,-.92,.92)
        vd=np.clip(ik.velocity(q,T)-np.asarray(snap['qd'])[:5],-2.9,2.9)
        for gain,tw in ((.66,0.),(1.,.85)):
            r=replay.copy()
            r[:,:5]+=gain*early[:,None]*offset+tw*(DT*(elapsed-when)*swing)[:,None]*vd
            result.append(dict(ref=r,at=when,kind=f'world-retarget-{roll}-{gain}'))
    return result


def shortlist(a,c,old,anchor,physical_source,fork,rounds,seed):
    tape.setup(a,c,old,anchor)
    for u in [ZERO]*fork:a.exchange(u,mpc.FAR_COMMAND)
    prefix=[e for e in old['events'] if e['time']<=a.data.time+1e-8]
    if digest_json(prefix)!=digest_json(a.events):raise ValueError('Changed first approach through far separation')
    bases=preparation_bases(a,physical_source,fork)
    labels=np.arange(NATIVE_BATCH)%len(bases)
    rng=np.random.default_rng(seed)
    z=qmc.Sobol(16,scramble=True,seed=int(rng.integers(1,2**30))).random_base2(6)[:NATIVE_BATCH]
    z=(2*z-1.)*.73
    z[:len(bases)]=0.
    start=a.data.time
    roll=Rollout(a,1)
    rank=[]; trace=[]; proposals=[]
    for i in range(rounds):
        q=impulse.schedules(bases,labels,z)
        fb=np.zeros((len(q),9))
        u,s=roll.trajectories(q,qual.AIM,float(physical_source['impact']['time']-start+.20),feedback=fb)
        loss,contact,_,legal,inside,_=impulse.feedback(s,fb)
        ordered=np.argsort(loss)
        trace.append(dict(round=i+1,candidates=len(q),legal=int(legal.sum()),contact=int(contact.sum()),
                          interior=int(inside.sum()),best=float(loss[ordered[0]])))
        for j in ordered[:10]:
            raw_at=bases[labels[j]]['at']
            proposals.append(dict(actions=u[j,:max(1,int(raw_at)+15)].tolist(),loss=float(loss[j]),
                ranked_model_legal=bool(legal[j]),ranked_model_interior=bool(inside[j]),
                origin=bases[labels[j]]['kind'],round=i+1,predicted_depart=fb[j,2:5].tolist()))
        rank.extend((float(loss[j]),int(labels[j]),z[j].copy()) for j in ordered[:10])
        elite=sorted(rank,key=lambda t:t[0])[:12]
        labels=np.array([v[1] for v in elite],dtype=int)
        center=np.array([v[2] for v in elite])
        chosen=rng.integers(len(elite),size=NATIVE_BATCH-len(elite))
        labels=np.r_[labels,labels[chosen]]
        z=np.vstack([center,center[chosen]+rng.normal(0.,max(.25,.60-i*.10),size=(len(chosen),16))]).clip(-2.50,2.50)
    unique=[]
    for v in sorted(proposals,key=lambda o:(not o['ranked_model_interior'],not o['ranked_model_legal'],o['loss'])):
        u=np.asarray(v['actions'])
        if any(np.sqrt(np.mean((u[:min(len(u),len(w[:]))]-w[:min(len(u),len(w[:]))])**2))<.026
               for w in (np.asarray(t['actions']) for t in unique)):
            continue
        unique.append(v)
    return trace,unique


def phys(a,clear,c,old,anchor,fork,proposals,n,fallback=()):
    trials=[]
    for u in proposals[:n]:
        actual=tape.matched_motion(a,c,old,anchor,[ZERO]*fork+u['actions']+[ZERO]*155,clear)
        if not actual['same']:raise ValueError('Changed exact incoming events under planned walk')
        actual['prediction']={k:v for k,v in u.items() if k!='actions'}
        trials.append(actual)
    legal=[v for v in [*trials,*fallback] if qual.received(v,True)]
    if not legal:return trials,None
    winner=min(legal,key=lambda r:r['contact']['radial_m'])
    again=tape.matched_motion(a,c,old,anchor,winner['commands'],clear)
    if not qual.received(again,True) or digest_json(again['events'])!=digest_json(winner['events']):
        raise ValueError('The strongest predicted walk branch did not replay')
    return trials,winner


def walk():
    contract()
    g=_read(PREFLIGHT)
    if not g['complete']:raise ValueError('Complete the cheap preflight before staging')
    dock=dict(protocol=_hash(PLAN),preflight=_hash(PREFLIGHT),ids=list(WALK_IDS),offsets=list(OFFSETS),
              round_size=NATIVE_BATCH,rounds_per_step=2,physical_evaluations_per_step=ACTUAL,
              stop='A shot stops moving inward after its first nonpaying physical stage. At each reached mount, '
                   'the start-from-original control receives as many locator calls and CAD validations there '
                   'as the chain has consumed across all of its planned visited mounts. Stage 9 cm is shared. '
                   'No center score is opened as an RGB result before repeated correct stock landing.')
    if not ASSAY.exists():_write(ASSAY,dock)
    if _read(ASSAY)!=dock:raise ValueError('Modified continuation or equal-budget controls')
    d=_read(TRAIN) if TRAIN.exists() else dict(assay=_hash(ASSAY),rows=[],complete=False)
    if d['assay']!=_hash(ASSAY):raise ValueError('Changed training docket')
    archive={r['case']['id']:r for r in _read(donor.DONORS)['rows']}
    raw={(r['dx'],r['id']):r['replay'] for r in g['rows']}
    with lateral.fixture.school.enabled(cameras=False):
        for k,dx in enumerate(OFFSETS[1:],1):
            for ident in WALK_IDS:
                if any(r['dx']==dx and r['id']==ident for r in d['rows']):continue
                s=archive[ident]
                c,old,anchor=qual.get(_read(Path(s['case']['source'])),s['case'])
                q=g['geometry'][str(dx)]['ready'];prev=OFFSETS[k-1]
                root=dict(impact=s['impact'],paid=raw[.12,ident],ready=g['geometry'][str(.12)]['ready'])
                before=next((r['source_next'] for r in d['rows'] if r['dx']==prev and r['id']==ident),None)
                if k>1 and before is None:continue
                with stage_mount(dx),mpc.centered(q):
                    a=mpc.arena(width=64,height=48)
                    cad=mpc.arena(width=64,height=48,detail='cad')
                    guard=qual.GripClearance(cad.model,stock=True)
                    try:
                        seed=[127046,ident,k]
                        trace,options=shortlist(a,c,old,anchor,before or root,s['fork'],2,seed)
                        tests,paid=phys(a,guard,c,old,anchor,s['fork'],options,ACTUAL,[raw[dx,ident]])
                        if k>1:
                            t0,o0=shortlist(a,c,old,anchor,root,s['fork'],2*k,seed)
                            v0,p0=phys(a,guard,c,old,anchor,s['fork'],o0,ACTUAL*k,[raw[dx,ident]])
                            direct=dict(native=t0,tested=v0,paid=p0)
                        else:direct=dict(shared_first_stage=True)
                        onward=None if not paid else dict(impact=impression(a,c,old,anchor,paid),paid=paid,ready=q)
                    finally:a.close();cad.close()
                d['rows'].append(dict(id=ident,dx=dx,based_on=prev,source_next=onward,
                                      walked=dict(native=trace,tested=tests),direct=direct))
                _write(TRAIN,d)
                print('walk',ident,dx,'walked',None if not paid else paid['contact']['radial_m'],
                      'direct',('shared' if k==1 else None if not p0 else p0['contact']['radial_m']),flush=True)
    d['complete']=True
    _write(TRAIN,d)


def verify_center():
    contract()
    d=_read(TRAIN)
    if not d['complete']:raise ValueError('Complete the matched walk before opening centered replays')
    ready,_=donor.receipt()
    archive={r['case']['id']:r for r in _read(donor.DONORS)['rows']}
    rows=[]
    with lateral.fixture.school.enabled(cameras=False),stage_mount(0.),mpc.centered(ready[0.]):
        a=mpc.arena(width=64,height=48)
        cad=mpc.arena(width=64,height=48,detail='cad')
        guard=qual.GripClearance(cad.model,stock=True)
        try:
            for r in d['rows']:
                if r['dx']!=0.:continue
                donor_row=archive[r['id']]
                spec=donor_row['case']
                c,old,anchor=qual.get(_read(Path(spec['source'])),spec)
                for arm in ('walked','direct'):
                    for i,v in enumerate(r[arm]['tested']):
                        if not qual.received(v):continue
                        replay=tape.matched_motion(a,c,old,anchor,v['commands'],guard)
                        if not qual.received(replay) or digest_json(replay['events'])!=digest_json(v['events']):
                            raise ValueError('Centered rim witness does not repeat')
                        impact=impression(a,c,old,anchor,replay)
                        y=next(e['ball'][1] for e in replay['events'] if e['kind']=='legal_return'
                               and e['side']==1 and e['time']>impact['time'])
                        rows.append(dict(id=r['id'],arm=arm,candidate=i,impact=impact,
                                         far_landing_y_m=y,event_sha256=digest_json(replay['events']),
                                         physical=replay))
                        print('centered repeat',r['id'],arm,i,replay['contact']['radial_m'],y,flush=True)
        finally:a.close();cad.close()
    _write(WITNESS,dict(protocol=_hash(PLAN),source=_hash(TRAIN),rows=rows,complete=True))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('plan','preflight','walk','verify-center'))
    s=p.parse_args()
    dict(plan=contract,preflight=preflight,walk=walk,**{'verify-center':verify_center})[s.stage]()
