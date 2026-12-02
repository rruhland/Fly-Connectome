"""Measure the signed projectile change from public stereo and encoders, including wrong-way hits."""

import argparse
from contextlib import closing
from pathlib import Path

import numpy as np

from . import tt274_direct_rate_search as prior
from .tt19_view_full_game import digest_json
from .tt29_rally_physics import BladeIK, DRAG
from .tt31_ready import centered
from .tt33_joint import FAR_COMMAND, resources
from .tt4_transfer_trial import _hash, _read, _write
from .tt203_public_effect import detect
from .tt54_training_speedups import enabled

ROOT = Path('artifacts/tt277_signed_echo')
PLAN = ROOT/'protocol.json'
PRE = 4
POST = 4
GRAVITY = np.array([0.,0.,-9.81])


def seal():
    previous = prior.ROOT/'results.json'
    p = _read(previous)
    paths = [Path(x['control_file']) for x in p['practice']]
    receipt = dict(schema='tt277-bidirectional-public-impulse-v1',
        inputs={str(f):_hash(f) for f in (*paths,previous,Path(__file__))},
        assignments=[str(x) for x in paths], repetition='zero',
        observation='Re-read the completed issued TT274 tapes through the same fixed stereo at 30 Hz. '
                    'Use full stereo centroids plus encoder blade pose, not the legacy abs(vy) direction gate. '
                    'Read only a causal prior optical gate to limit pictures. Choose a short continuous broken '
                    'arcing fit from visual innovation near the observed blade. Negative longitudinal motion '
                    'can be an actual outgoing failure. An uninterrupted arc passing the plausible contact '
                    'window is separate no-contact evidence. Missing stereo never emits an outgoing label.',
        gate='Fit a continuous no-kink comparator on the same samples. Require ≥3 real pre and post '
             'pictures, kink RMS gain ≥2.4 mm, jump ≥.65 m/s, inferred incident vy≤−1.25 m/s and '
             'near an encoder-located blade (<.127 m). Independently grade signed effects against real '
             'native outcomes with no native clocks/labels used to fit or choose. Before any new physical '
             'proposals require exact repeated visual measurement, both no-contacts rejected as not '
             'deflections, ≥4 actual visible contacts and at least one informative antithetic pair with '
             'a bidirectional lateral-effect contrast resolved in uncertainty.',
        thresholds=dict(picture_hz=30,max_rms_m=.010,minimum_rms_gain_m=.0024,minimum_jump_mps=.65,
                        blade_gap_m=.127,maximum_incident_y_mps=-1.25,
                        close_heading_uncertainty_mps=.45,edge_audio_gap=.04))
    ROOT.mkdir(parents=True,exist_ok=True)
    if PLAN.exists() and receipt!=_read(PLAN):
        raise ValueError('Sealed observations changed')
    if not PLAN.exists():
        _write(PLAN,receipt)
    return receipt


def replay(file):
    """Exact motors, same sensor geometry. Native events only authenticate the completed replay."""
    d = _read(file)
    c, row = d['cards'][0], d['rows'][0]
    k0 = row['tt274']['gate']['tick']
    points, encoders = [], []
    with centered(d['ready']),closing(prior.base.opponent.arena()) as a:
        cam, rig, *_ = resources(a)
        ik = BladeIK(a)
        a.launch(row['shot'], card=c)
        a.partner.reset(seed=c['seed'])
        with closing(cam):
            for k, u in enumerate(row['actions']):
                if k0-6<=k<=k0+49:
                    q = a.joints.copy()
                    encoders.append([k,*q.tolist(),*ik.pose(q[:5])[0].tolist()])
                    if not k%2:
                        p = detect(cam.capture(),rig)
                        if p is not None:
                            points.append([k,*p.tolist()])
                a.exchange(u,FAR_COMMAND)
        if digest_json(a.events)!=digest_json(row['events']) or digest_json(a.point_placements())!=digest_json(row['placements']):
            raise ValueError('Recorded training actions or physical opponent do not replay exactly')
    return dict(gate=k0,stereo=points,encoders=encoders,received=row['tt274']['issued'],
                action_tape_sha256=digest_json(row['actions']),event_sha256=digest_json(row['events']))


def acceleration(v):
    return GRAVITY - DRAG*np.linalg.norm(v)*v


def linear(t,p):
    return np.linalg.lstsq(np.c_[np.ones(len(t)), t],p,rcond=None)[0]


def velocity(t,p):
    tt = t-t.mean()
    return linear(tt,p-.5*tt[:,None]**2*GRAVITY)[1]


def fit(scene):
    q = np.asarray(scene['stereo'],dtype=float).reshape(-1,4)
    enc = np.asarray(scene['encoders'],dtype=float).reshape(-1,10)
    if len(q)<6:
        return dict(kind='unresolved', reason='fewer_than_six_stereo_points')
    t,p = q[:,0]/60,q[:,1:4]
    best = []
    for i in range(3,len(q)-2):
        l,r = t[i-1],t[i]
        if r-l>.074 or not scene['gate']<=q[i,0]<=scene['gate']+25:
            continue
        head = np.arange(max(0,i-PRE),i)
        tail = np.arange(i,min(len(q),i+POST))
        if t[i-1]-t[head[0]]>.125 or t[tail[-1]]-t[i]>.125:
            continue
        ix = np.r_[head,tail]
        v0 = velocity(t[head],p[head])
        v1 = velocity(t[tail],p[tail])
        a0,a1 = acceleration(v0),acceleration(v1)
        for time in np.linspace(l+.0008,r-.0008,9):
            s = t[ix]-time
            a = np.where(s[:,None]<0.,a0,a1)
            z=p[ix]-.5*s[:,None]**2*a
            matrix = np.c_[np.ones(len(s)),np.minimum(0.,s),np.maximum(0.,s)]
            coeff = np.linalg.lstsq(matrix,z,rcond=None)[0]
            center, incoming, outgoing = coeff
            native_blade = np.array([np.interp(time,enc[:,0]/60,enc[:,k]) for k in range(7,10)])
            gap = float(np.linalg.norm(center-native_blade))
            rmse = float(np.sqrt(np.mean(np.sum((z-matrix@coeff)**2,axis=1))))
            flatten = p[ix]-.5*s[:,None]**2*a0
            free = linear(s,flatten)
            free_rms = float(np.sqrt(np.mean(np.sum((flatten-np.c_[np.ones(len(s)),s]@free)**2,axis=1))))
            delta = outgoing-incoming
            if (not -1.75 < center[1] < -1.23 or gap>.127 or rmse>.010 or free_rms-rmse<.0024
                    or incoming[1]>-1.25 or np.linalg.norm(delta)<.65):
                continue
            record = dict(time_s=float(time), available_s=float(t[tail[-1]]),
                          center=center.tolist(),incoming=incoming.tolist(),outgoing=outgoing.tolist(),
                          impulse=delta.tolist(),rms_m=rmse,one_arc_rms_m=free_rms,body_gap_m=gap,
                          pre_points=len(head),post_points=len(tail))
            best.append((rmse+.020*gap-.15*(free_rms-rmse),record))
    if best:
        winner = min(best,key=lambda r:r[0])[1]
        # Retain nearby equally well-supported alternatives as observational
        # uncertainty rather than reading a native event to pick a clock.
        alt = np.asarray([z['outgoing'] for v,z in best if v<=min(a[0] for a in best)+.002])
        winner['outgoing_min'] = alt.min(axis=0).tolist()
        winner['outgoing_max'] = alt.max(axis=0).tolist()
        return dict(kind='observed_deflection', **winner)
    # An uninterrupted not-deflected flight is a hard contrast when stereo
    # tracks it well past the gate. Lack of a return is not enough to choose it.
    ids=np.flatnonzero((p[:,1] < -1.05) & (p[:,1] > -2.0))
    if len(ids)>=7 and p[ids[-1],1]<-1.72 and np.max(np.diff(t[ids]))<.070:
        t0=t[ids]-t[ids].mean()
        a=acceleration(velocity(t[ids],p[ids]))
        z=p[ids]-.5*t0[:,None]**2*a
        Q=linear(t0,z)
        error=float(np.sqrt(np.mean(np.sum((z-np.c_[np.ones(len(t0)),t0]@Q)**2,axis=1))))
        if error<=.0075 and Q[1,1]<-1.30:
            return dict(kind='observed_through_flight',stereo_rms_m=error,samples=len(ids))
    return dict(kind='unresolved',reason='no_supported_break_or_through_flight')


def audit(scene, note, physical):
    # This is never used to align the camera clock or fit its variables.
    a = physical['outgoing_native_diagnostic']
    if a is None or note['kind']!='observed_deflection':
        return dict(physical_contact=physical['touch'], true_after=a)
    err=np.asarray(note['outgoing'])-a
    return dict(physical_contact=physical['touch'], true_after=a, error_mps=err.tolist(),
                norm_error_mps=float(np.linalg.norm(err)), wrong_way_match=bool((note['outgoing'][1]<0.)==(a[1]<0.)))


def qualify():
    p=seal()
    src=_read(prior.ROOT/'results.json')['practice']
    supported=[]
    for case in src:
        path=Path(case['control_file'])
        d=ROOT/(case['label']+'-public.json.gz')
        if d.exists():
            value=_read(d)
        else:
            with enabled():
                value=replay(path)
            _write(d,value)
        choice=fit(value)
        supported.append(dict(label=case['label'],geometry=choice,native_eval=audit(value,choice,case),
                              trajectory_sha256=_hash(d)))
        print(case['label'],choice['kind'],choice.get('outgoing'),supported[-1]['native_eval'],flush=True)
    with enabled():
        again=replay(Path(src[0]['control_file']))
    same=(again==_read(ROOT/'zero-public.json.gz'))
    visible=[x for x in supported if x['geometry']['kind']=='observed_deflection'
             and x['native_eval']['physical_contact']]
    no_contacts=[x for x in supported if not x['native_eval']['physical_contact']]
    contrast=[]
    for i in range(1,len(supported)-1,2):
        a,b=supported[i:i+2]
        A,B=a['geometry'],b['geometry']
        if A['kind']!=B['kind'] or A['kind']!='observed_deflection':
            continue
        sign_observed = float(A['outgoing'][0] - B['outgoing'][0])
        sign_native = float(a['native_eval']['true_after'][0]-b['native_eval']['true_after'][0])
        # Overlapping optical intervals cannot set a trusted lateral exploration polarity.
        certain = max(A['outgoing_min'][0]-B['outgoing_max'][0],B['outgoing_min'][0]-A['outgoing_max'][0]) >= .23
        contrast.append(dict(pair=[a['label'],b['label']],delta_x_optical_mps=sign_observed,
                             delta_x_native_eval_mps=sign_native,certain=bool(certain),
                             correct_direction=bool(sign_observed*sign_native>0.)))
    passed=bool(same and len(visible)>=4 and len(no_contacts)==2 and
          all(x['geometry']['kind']=='observed_through_flight' for x in no_contacts) and
          any(x['certain'] and x['correct_direction'] for x in contrast))
    _write(ROOT/'results.json',dict(planned_sha256=_hash(PLAN),readouts=supported,exact_camera_repeat=same,
                                  passed=passed,visible_contacts=len(visible),signed_contrasts=contrast))
    print('TT277',passed,'repeat',same,'contacts',len(visible),'contrasts',contrast,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('seal','qualify'))
    (seal if p.parse_args().stage=='seal' else qualify)()
