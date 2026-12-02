"""Measure newly attained bidirectional preparation before attempting scored acquisition."""
from argparse import ArgumentParser
from contextlib import closing
from pathlib import Path
from time import process_time, perf_counter

import numpy as np
from scipy.optimize import least_squares

from . import tt341_headless_prefix as fork, tt363_local_invites as sources
from .tt19_view_full_game import digest_json
from .tt29_rally_physics import BladeIK
from .tt29_vision_replay import ArmClearance, clearance_final, mujoco
from .tt339_achieved_inverse import exact_controls
from .tt4_transfer_trial import _hash, _read, _write

ROOT=Path('artifacts/tt372_reversal_reserve')
PLAN=ROOT/'protocol.json'
RESULT=ROOT/'reserve.json'
ARCHIVE=Path('artifacts/tt328_continuous_feedback/stock.json.gz')
COVER=Path('artifacts/tt328_continuous_feedback/coverage/stock.json.gz')
TRAIN=(10330,14044)
HELD=11066
PAID=12642
LEG=1
DT=1/60.
MODES=('forward','height')
WORLDS=np.array([[0.,1.,0.],[0.,0.,1.]])
PREP=10
ENTER=4
REVERSE=8
PAD=.18
AMOUNT=.80
EARLY_SPEED=.075


def archive(i):
    doc=_read(ARCHIVE);k=next(j for j,c in enumerate(doc['cards']) if c['id']==i)
    return doc,doc['cards'][k],doc['rows'][k]


def seal():
    if PLAN.exists():
        out=_read(PLAN)
        if any(_hash(Path(f))!=v for f,v in out['pins'].items()):raise ValueError('Fixed body and ordinary game layout changed')
        return out
    cover=_read(COVER);p=[]
    if cover['source_sha256']!=_hash(ARCHIVE):raise ValueError('Find independent physical receipt and native stock evidence')
    for i in (*TRAIN,HELD,PAID):
        doc,c,r=archive(i);prefix=sources.exact.h.high.later.feed_prefix(c,r,LEG)
        physical=next(x for x in cover['games'] if x['id']==i)['requests'][LEG]
        o=next(v for v in r['placements']['delivered'] if v['leg']==LEG)
        label='scored_practice' if i in TRAIN else 'paid_protection' if i==PAID else 'held_untouched'
        if not prefix or physical['paid']!=(i==PAID) or (i!=PAID and (physical['proof']!='timed_patch' or o['near_contact'])):
            raise ValueError('Lost true reachable training, held or paid protection geometry')
        p.append(dict(card=c,id=i,leg=LEG,access=label,prefix=prefix,baseline_witness=physical,
                      incoming=sources.exact.arrival(r['events'],o),
                      baseline_delivery_s=o['far_contact']['time'],actual_native_bounce_s=o['near_bounce']['time']))
    paths=(Path(__file__),ARCHIVE,COVER,sources.exact.h.SOURCE,Path(sources.OP.__file__),Path(sources.DRIVER.__file__),
           sources.OP.ATLAS,sources.OP.ROUTES,sources.GAME.COURSE.OPTIC)
    s=dict(schema='tt372-finite-actual-reversal-reserve-and-online-practice',cases=p,
           pins={str(f):_hash(f) for f in paths},clock='After the previous actual legal near award, before any estimate of the '
                'new receive is needed. Compare a ten-clock smooth encoder-only entrance toward a stock geometry '
                'pose with joint reference room, against immediately issuing archived ordinary controls for the '
                'same ten-clock interval. Then issue two signs of actual enter-to-reverse sequence independent '
                'along direction sets derived solely from the body FK. No future ball, reward or release ID '
                'chooses the preparation or the blade directions.',
           work=dict(prep_clocks=PREP,enter_clocks=ENTER,reverse_clocks=REVERSE,rail_margin_rad=PAD,absolute_limit=AMOUNT,
                     qualitative_gate='Advancement requires both ordinary controlled contexts to improve the worst '
                       'sign across the two genuinely measured forward or vertical reversal axes by at least '
                       '.075 m/s on some same axis, preserve the other direction within .125 m/s, and avoid '
                       'delaying observed signed reversal by more than two control clocks. No CAD penetration.'),
           acquisition_if_open='Two short, repeatable real ordinary misses are practice. At most four novel continuous '
                 'branches per loss, centered on an acquired preparation and height/forward earned effects. No '
                 'infinite random reruns or native nominal legality gate. Body/shaping observations from publicly '
                 'selected real RGB and own encoders. Reward only an actual legal own score plus real powered '
                 'reply. Preserve any achieved commands with immutable head and observation evidence. '
                 'No treatment on reserved untouched or paid until a genuinely paid learned action, then read '
                 'the frozen updated coefficients on both exactly as assigned.')
    ROOT.mkdir(exist_ok=True,parents=True);_write(PLAN,s)
    print('TT372 fixed training and held order',[(q['id'],q['access']) for q in p],flush=True)
    return s


def prep_pose(ik,ready):
    """A joint-interior posture with no height or side commitment to a ball."""
    cap=(ik.low+PAD,ik.high-PAD);mid=np.clip(ready,*cap);p,n=ik.pose(ready)
    def fun(x):
        q,m=ik.pose(x)
        return np.r_[2.0*(q-p),.16*(m-n),.12*(x-mid)]
    def jac(x):
        _,_,J,N=ik.pose(x,jacobian=True)
        return np.r_[2.0*J,.16*N,.12*np.eye(5)]
    sol=least_squares(fun,np.clip(mid,cap[0]+1.e-7,cap[1]-1.e-7),jac=jac,bounds=cap,max_nfev=22).x
    q,m=ik.pose(sol)
    return sol,dict(zero_shift_mm=float(np.linalg.norm(q-p)*1000),normal_angle_deg=float(np.rad2deg(np.arccos(np.clip(n@m,-1,1)))))


def axes(ik,read):
    _,_,j,_=ik.pose(read,jacobian=True)
    y,z=(j.T@WORLDS.T).T
    yy=y/(np.linalg.norm(y)+1.e-12)
    z-=yy*(yy@z)
    return np.asarray([v/max(1.e-12,float(np.max(abs(v)))) for v in (y,z)])


def move_toward(ref,aim,stride,lo,hi):
    goal=np.clip(np.asarray(aim),lo,hi)
    return np.clip((goal-ref)/stride,-AMOUNT,AMOUNT)


def render_geometry(ik,a,stamp,u,ref):
    q=a.joints.copy();p,n=ik.pose(q[:5]);return dict(tick=stamp,issued=u.tolist(),reference=ref.tolist(),q=q.tolist(),
                                                     blade=p.tolist(),normal=n.tolist())


def calculator(lines,world,sign):
    blade=np.asarray([r['blade'] for r in lines]);v=np.diff(blade,axis=0)@world/DT
    e=sign*v[:ENTER]; r=-sign*v[ENTER:]
    when=next((i+1 for i,x in enumerate(r) if x>EARLY_SPEED),None)
    return dict(enter_signed_speed_mps=float(np.max(e)),reverse_signed_speed_mps=float(np.max(r)),
                reverse_speed_first_threshold_clocks=when,
                reverse_signed_displacement_mm=float(1000*(-sign)*(blade[-1]-blade[ENTER])@world),
                measure_vector=v.tolist())


def actual(a,ctx,r,role,axis,sign,ready):
    ik=BladeIK(a);stride,lim=exact_controls(a);lo,hi=lim
    qref=a.data.ctrl[a._arm_ids[1][2]].copy()
    warm=qref.copy();motion=[];after=[]
    target,geometry=prep_pose(ik,ready[:5]);q0=np.asarray(a.joints).copy();guard_arena=sources.OP.arena(detail='cad')
    try:
        cad=ArmClearance(guard_arena.model,tolerance=0.);shadow=mujoco.MjData(guard_arena.model)
        a.sample_clearance(True);a._cad_reader=cad,shadow
        # Read the identical clock from the public previous legal return boundary.
        n=ctx['prefix']['prefix_controls'];signed=[]
        for j in range(PREP):
            u=np.array(r['actions'][n+j])
            if role=='room':
                s=(j+1)/PREP;s=s*s*(3.-2.*s)
                aim=warm[:5]+s*(target-warm[:5]);u[:5]=move_toward(qref[:5],aim,stride[:5],lo[:5],hi[:5])
            a.exchange(u,np.zeros(5));signed.append(u.tolist());qref=np.clip(qref+u*stride,lo,hi)
            motion.append(render_geometry(ik,a,n+j+1,u,qref))
        direction=axes(ik,a.joints[:5])[axis];safety_origin=np.asarray(a.joints)[:5].tolist()
        history=[dict(tick=n+PREP,blade=motion[-1]['blade'])]
        for j in range(ENTER+REVERSE):
            u=np.r_[direction*AMOUNT*(sign if j<ENTER else -sign),0.]
            a.exchange(u,np.zeros(5));signed.append(u.tolist());qref=np.clip(qref+u*stride,lo,hi)
            history.append(render_geometry(ik,a,n+PREP+j+1,u,qref))
        verdict=calculator(history,WORLDS[axis],sign)
        clear=clearance_final(a,cad,shadow)
        return dict(id=ctx['id'],initial_public_encoder=q0.tolist(),frame_of_actual_award=n,role=role,axis=MODES[axis],initial_sign=sign,
                    room_reference_target=target.tolist(),static_prep_geometry=geometry,axis_command_direction=direction.tolist(),
                    state_after_public_preparation=safety_origin,trajectory_preparation=motion,actual_reversal_trajectory=history,
                    measures=verdict,clearance=clear,raw_commands=signed,native_events=a.events)
    finally:guard_arena.close()


def verify(a,ctx,r):
    time=ctx['prefix']['prefix_controls']*DT
    original=[e for e in r['events'] if e['time']<=time+1.e-9]
    if digest_json(a.events)!=digest_json(original) or digest_json(original)!=ctx['prefix']['source_native_prefix_sha256']:
        raise ValueError('Original legally earned practice boundary did not replay physically')


def assess(p,rows):
    checks=[];safe=all(q['clearance']['penetration_samples']==0 for q in rows)
    for ctx in (c for c in p['cases'] if c['access']=='scored_practice'):
        for mode in MODES:
            a,b=[{q['initial_sign']:q['measures'] for q in rows if q['id']==ctx['id'] and q['axis']==mode and q['role']==r}
                 for r in ('stock','room')]
            low=lambda x:min(v['reverse_signed_speed_mps'] for v in x.values())
            ms=lambda r,k:r[k]['reverse_speed_first_threshold_clocks'] or REVERSE+1
            clocks=max(ms(b,k)-ms(a,k) for k in a)
            delta=low(b)-low(a);worst=min(b[k]['reverse_signed_speed_mps']-a[k]['reverse_signed_speed_mps'] for k in a)
            checks.append(dict(id=ctx['id'],axis=mode,stock=a,room=b,minimum_reversal_mps_gain=delta,
                               worst_single_sign_change_mps=worst,maximum_reverse_latency_change_ticks=clocks,
                               clears_gain=bool(delta>=.075 and worst>=-.125 and clocks<=2)))
    ready=any(all(v['clears_gain'] for v in checks if v['axis']==m) for m in MODES) and safe
    out=dict(protocol_sha256=_hash(PLAN),cases=TRAIN,actual_rows=len(rows),no_CAD_penetration=safe,
             capacity_cross_context=checks,opens_scored=bool(ready))
    _write(RESULT,out);print('TT372 capacity',out,flush=True)
    return out


def run():
    fork.check_worker();p=seal();raw=[];folder=ROOT/'physical';folder.mkdir(exist_ok=True)
    for ctx in (v for v in p['cases'] if v['access']=='scored_practice'):
        i=ctx['id'];d,c,r=archive(i)
        with sources.DRIVER.enabled(),sources.exact.h.old.base.native.centered(d['ready']),closing(sources.OP.arena()) as a:
            a.launch(r['shot'],card=c);a.partner.reset(seed=c['seed'])
            for u in r['actions'][:ctx['prefix']['prefix_controls']]:a.exchange(u,np.zeros(5))
            verify(a,ctx,r);fork.check_worker(a);note=[fork.state(a),digest_json(a.events)]
            for axis in range(len(MODES)):
                for sign in (-1,1):
                    for role in ('stock','room'):
                        path=folder/f'{i}-{MODES[axis]}-{sign}-{role}.json'
                        if path.exists():
                            rec=_read(path)
                            if rec['parent_native_sha256']!=note[0] or rec['protocol_sha256']!=_hash(PLAN):raise ValueError('Changed evidence')
                        else:
                            x,cpu=fork.serial_child(actual,a,ctx,r,role,axis,sign,np.asarray(d['ready']))
                            if note!=[fork.state(a),digest_json(a.events)]:raise ValueError('Child changed exact native boundary')
                            rec=dict(x,child_cpu=cpu,parent_native_sha256=note[0],protocol_sha256=_hash(PLAN));_write(path,rec)
                        raw.append(rec)
                        print('TT372 issued body',i,role,MODES[axis],sign,rec['measures'],flush=True)
    return assess(p,raw)


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__);cli.add_argument('stage',choices=('seal','run'));s=cli.parse_args().stage
    seal() if s=='seal' else run()
