"""Bounded optical-error search around one attained stock-arm low graze."""

import argparse
from pathlib import Path
from time import process_time, perf_counter
from unittest.mock import patch

import numpy as np

from . import tt214_achieved_repertoire as graze
from .tt4_transfer_trial import _hash, _read, _write
from .tt19_view_full_game import digest_json
from .tt32_opponent import stereo
from .tt37_opponent_audit import CourtClearance
from .tt44_paired_credit import State
from .tt48_contact_patch import suffix

ROOT = Path('artifacts/tt219_optical_miss_correction')
PLAN, CHECK, TRIALS = (ROOT / f for f in ('protocol.json', 'optical-anchor.json', 'trials.json.gz'))
MP = graze.MP
SEED = 219291126
NET = .9325
DESIRED = .97
RADIUS = np.array([.025, .027, .027, .034, .034, .70])
SIGHT_PERIOD = 2
BUDGET = 29  # anchor plus 12 common two-sided and two batches of eight per algorithm


def source():
    d = _read(graze.OUT)
    r = next(r for r in d['rows'] if r['case']['id'] == 4790)
    old = _read(Path(r['case']['source']))['rows'][r['case']['index']]
    branch = r['actual']['achieved-repertoire']
    if branch['landed'] or not branch['actual'] or d['protocol'] != _hash(graze.PLAN):
        raise ValueError('Expected unchanged actual wing-low failed anchor')
    return r, old, branch


def seal():
    r, _, branch = source()
    p = dict(files={str(f):_hash(f) for f in (graze.OUT, graze.PLAN, Path(r['case']['source']),
             Path(__file__).resolve().relative_to(Path.cwd()))}, seed=SEED, source=r['case'],
             anchor=branch['event_sha256'], radius_radians_plus_last_frames=RADIUS.tolist(),
             exposure_hz=60//SIGHT_PERIOD, budget=dict(per_method=BUDGET, shared=13, steps_each=2, batch=8),
             observation='Original fixed stereo RGB and calibrated rays only. Find the first supported reverse-to-forward departure in the near zone. Fit the final descending uninterrupted track as z(y), extrapolated at most .40m to the net plane. Lateral position is never inferred from hidden ball data. Missing or inconsistent camera support gets no graded credit.',
             proposal='Keep the exact issued graze path. Overlay a small coordinated six-dimensional adjustment (five smoothly gated reference-angle offsets and fractional phase shift) within common signed-rate bounds. Local motor perturbation timing is derived from the anchor camera reversal. Twenty-nine actual diagnostic continuations per method including thirteen shared. Same trust limits and antithetic paired directions. Directional actor fits a local ridge slope from scalar public reward plus a continuous camera clearance/lateral error, retains its best measured center and tests a pair along the inferred direction each round. Direction-blind fits the same rule to scalar reward only, with a fixed random tie order and random axis when no reward gradient exists. It captures and charges for the identical RGB but does not consume it. Public score dominates if a proposal pays.',
             gate='No search if source does not reproduce the original wing graze exactly after actual camera reads, or RGB cannot recover a supported signed under-net miss. No further search or live tests without a distinct optical-selected actual legal return plus genuine powered far answer with no CAD penetration. Before any prospective transfer require a clean interior contact at <=45mm or two such distinct answered tapes separated by at least .20 normalized action distance. No claim of portable learning from these same-state forks.',
             boundary='Native snapshot repeat diagnostic, no privileged training inputs, no optimizer receives actual native contacts/trajectory/landing. Score function sees only RGB track and a public legal-return pulse. Actual referee outcomes, CAD, and independent seeds are checked on evaluation only. No simulation teleport of the arriving ball or different controller physics.')
    if PLAN.exists() and _read(PLAN)!=p:
        raise ValueError('Cannot alter predeclared pilot')
    _write(PLAN,p)


def setup():
    g = _read(PLAN)
    if any(_hash(Path(f)) != sha for f, sha in g['files'].items()):
        raise ValueError('Changed sealed assay input')
    graze.station.nice_required()
    return g


def optical(track):
    """No true clock of contact, ball outcome or arena state. Input is completed RGB rays only."""
    if len(track) < 8:
        return None
    x = np.asarray(track)
    t, y, z = x[:,0], x[:,2], x[:,3]
    edge = np.diff(y)/np.diff(t)
    for i in range(1,len(x)-5):
        if (not -2.<y[i]<-1.02 or min(edge[max(0,i-4):i])>-.85 or
                np.min(edge[i:i+4])<.65 or t[i+4]-t[i]>.21):
            continue
        end = i+1
        segment = []
        for j in range(i+1,len(x)):
            if (y[j] <= y[j-1]+.008 or t[j]-t[j-1]>.114 or y[j] > .39
                or (len(segment)>=5 and z[j]<.81)):
                break
            segment.append(j)
            end = j
        if len(segment)<7 or not -.40<y[end]<.40:
            continue
        s = x[segment[-10:]]
        ds=s[:,2]-s[-1,2]
        if np.ptp(ds)<.19 or len(s)<6:
            continue
        zz=np.linalg.lstsq(np.c_[np.ones(len(ds)),ds,ds**2],s[:,3],rcond=None)[0]
        xx=np.linalg.lstsq(np.c_[np.ones(len(ds)),ds],s[:,1],rcond=None)[0]
        rms=float(np.sqrt(np.mean((np.c_[np.ones(len(ds)),ds,ds**2]@zz-s[:,3])**2)))
        if rms>.016 or not -5.<zz[2]<.4:
            continue
        d=-s[-1,2]
        x_net=float(xx@np.array([1.,d])); z_net=float(zz@np.array([1.,d,d*d]))
        if not .4<z_net<1.55 or abs(x_net)>1.08:
            continue
        loss=min(.42, float(max(0., DESIRED-z_net) + .32*max(0.,abs(x_net)-.44)))
        return dict(reversal_time_s=float(t[i]), last_y_m=float(y[end]), fit_rms_m=rms,
                    fit_samples=len(s), used_exposures=len(segment),x_net_m=x_net,z_net_m=z_net,
                    clearance_to_ball_center_m=z_net-NET, miss_loss=loss)
    return None


def actions(base, theta, clock, stride):
    if not np.any(theta):
        return base.copy()
    q=np.asarray(theta)*RADIUS
    i=np.arange(len(base),dtype=float)
    fall=np.clip((i-clock-5.)/8.,0.,1.)
    rise=np.clip((i-clock+15.)/12.,0.,1.)
    smooth=lambda x:x*x*(3.-2.*x)
    env=smooth(rise)*(1.-smooth(fall))
    tape=base.copy()
    if q[5]:
        for k in range(5):
            tape[:,k]=np.interp(i+q[5]*env,i,base[:,k])
    add=np.diff(np.r_[0.,env])[:,None]*q[:5]/stride[:5]
    tape[:,:5]=np.clip(tape[:,:5]+add,-.8,.8)
    return tape


def loss(entry, *, direction):
    # Do not accept native alignment, bounce positions, or nonpublic truth here.
    pay, obs = entry['credit']
    if pay:
        return -1.
    return .46 if direction and obs is None else obs['miss_loss'] if direction else 0.


def choose(entries, picked, center, *, direction):
    values=np.array([loss(e,direction=direction) for e in entries]); pref=np.array(picked)
    rank=np.lexsort((pref, values))
    # Among zero-reward blind probes there is no observed new improvement.
    chosen=rank[0] if direction or np.min(values)<0 else 0
    x=np.array([e['theta'] for e in entries])-np.asarray(entries[chosen]['theta'])
    w=np.exp(-np.linalg.norm(x,axis=1)**2/2.8)
    v=values-values[chosen]
    dx=-np.linalg.solve(x.T@(w[:,None]*x)+.26*np.eye(x.shape[1]), x.T@(w*v))
    n=np.linalg.norm(dx)
    if n<=1e-8:
        dx=center
    else:
        dx/=n
    return np.asarray(entries[chosen]['theta']), dx, int(chosen)


def measure(a, snap, card, src, guard, census, tape):
    began=process_time(); captured=0; track=[]; net=[]
    base=a.exchange; native=a._contacts
    gball,gnet=(a._geom_ids[g] for g in ('ball','net'))
    def audit_contacts(incoming):
        for c in a.data.contact:
            if c.efc_address>=0 and set(c.geom)=={gball,gnet}:
                net.append([float(a.data.time), *np.asarray(c.pos).tolist()])
        return native(incoming)
    def exchange(near,far):
        nonlocal captured
        if a.steps%SIGHT_PERIOD==0:
            captured+=1
            p=census()
            if p is not None and np.isfinite(p).all() and -2.04<p[1]<.63 and .62<p[2]<1.65:
                track.append([a.steps*a.control_dt,*p])
        return base(near,far)
    with patch.object(a,'exchange',exchange), patch.object(a,'_contacts',audit_contacts):
        actual=suffix(a,snap,card,src,dict(leg=0),np.pad(tape,((0,120),(0,0))),clearance=guard)
    actual['same_receive_line']=digest_json(actual['delivered']['receive_line'])==digest_json(src['placements']['delivered'][0]['receive_line'])
    actual['powered_answer']=bool(actual['landed'] and actual['score']['opponent']>=2)
    if not (actual['same_receive_line'] and actual['matched_far_hit'] and actual['matched_near_bounce']):
        raise ValueError('Actual branch had a different arrival')
    actual['raw_net_constraints']=net
    return dict(credit=[actual['landed'],optical(track)],actual=actual,frames=captured,
                rgb_points=track,cpu_s=process_time()-began)


def diagnostic(a,row):
    events=row['events']
    bounce=next(e for e in events if e['kind']=='bounce' and e['time']>1.4)
    g=a.model.geom('net'); top=float(g.pos[2]+g.size[2]); v=bounce['incoming']
    t=(0.-bounce['location'][1])/v[1]
    z=float(bounce['ball'][2]+v[2]*t-4.905*t*t)
    return dict(bounce_y_m=bounce['location'][1], net_detected=bool(row['raw_net_constraints']),
                near_plane_counterfactual_drag_free_ball_z_m=z, net_top_m=top,
                near_plane_ball_center_deficit_m=float(top+.02-z), bounce_vz_mps=v[2],
                fault=next(e['reason'] for e in events if e['kind']=='point'))


def run(stage):
    setup(); r, src, old = source(); card=r['case']['card']; began=perf_counter()
    with graze.station.enabled(),MP.centered(_read(graze.PLAN)['ready']):
        a=MP.arena(); cad=MP.arena(width=64,height=48,detail='cad'); cam=None
        try:
            cam, rig, stride, _, _=MP.resources(a)
            guard=CourtClearance(cad.model,articulated=True)
            a.launch(src['shot'],card=card); a.partner.reset(seed=card['seed'])
            for u in r['planar_native_commands']:
                a.exchange(u,MP.FAR_COMMAND)
            snap=State(a); base=np.array(old['controls'][:graze.MOVE]); start=a.steps
            lookup=lambda:stereo(cam.capture(),rig.fixed)
            first=measure(a,snap,card,src,guard,lookup,base)
            first['theta']=np.zeros(len(RADIUS)).tolist()
            if first['actual']['event_sha256']!=old['event_sha256']:
                raise ValueError('Original measured wing graze changed under stereo camera measurement')
            seen=first['credit'][1]
            qualified=bool(seen and seen['clearance_to_ball_center_m']<-.045)
            verify=dict(protocol=_hash(PLAN),id=r['case']['id'],anchor=first,gate=qualified,
                        diagnostics=diagnostic(a,first['actual']))
            if stage=='inspect':
                _write(CHECK,verify)
                print('anchor',seen,verify['diagnostics'],first['frames'],len(first['rgb_points']),first['cpu_s'],flush=True)
                return
            prev=_read(CHECK)
            if prev['protocol']!=_hash(PLAN) or first['credit']!=prev['anchor']['credit']:
                raise ValueError('Camera observation changed')
            if not qualified:
                print('Stop, public optical feedback unsupported',flush=True)
                return
            clock=round(seen['reversal_time_s']*60)-start
            rng=np.random.default_rng(SEED)
            directions=np.linalg.qr(rng.normal(size=(6,6)))[0].T
            def trial(theta):
                res=measure(a,snap,card,src,guard,lookup,actions(base,theta,clock,stride))
                return dict(res,theta=np.asarray(theta).tolist())
            common=[first]+[trial(.90*sign*d) for d in directions for sign in (1.,-1.)]
            worlds={k:list(common) for k in ('optical-direction','direction-blind')}
            order=rng.random((2,BUDGET)); stages=[]
            for n,radius in enumerate((.90,.55)):
                candidates=np.linalg.qr(rng.normal(size=(6,6)))[0].T[:4]
                for name, e in worlds.items():
                    c,d,pick=choose(e,order[n,:len(e)],candidates[0],direction=name=='optical-direction')
                    stage_dir=np.vstack([d,candidates[1:]])
                    stage=[trial(np.clip(c+radius*s*z,-1.25,1.25)) for z in stage_dir for s in (1.,-1.)]
                    e.extend(stage)
                    stages.append(dict(method=name,round=n+1,center=pick,step_direction=d.tolist(),budget=len(e)))
                    print(stages[-1], 'RGB supported', sum(j['credit'][1] is not None for j in e),
                          'paid',sum(j['credit'][0] for j in e),'answered',sum(j['actual']['powered_answer'] for j in e),flush=True)
            _write(TRIALS,dict(protocol=_hash(PLAN),camera_anchor=_hash(CHECK),arm_clock_from_rgb=clock,
                              elapsed_s=perf_counter()-began, trials=worlds, selections=stages,complete=True))
        finally:
            if cam is not None:
                if cam.renderer._gl_context:
                    cam.renderer._gl_context.make_current()
                cam.close()
            a.close();cad.close()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('seal','inspect','run'))
    s=p.parse_args().stage
    seal() if s=='seal' else run(s)
