"""Actual TT503 prefix forks for bounded face/velocity acquisition."""
from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path
from time import monotonic, process_time
from unittest.mock import patch
import os

import numpy as np

from . import tt511_departure_action as action
from . import tt510_court_runtime as speed
from .tt44_paired_credit import State
from .tt4_transfer_trial import _hash, _read, _write
from .tt19_view_full_game import digest_json
from .tt_rally_credit import rally_outcomes
from .tt258_matched_receives import arrival

stock, base = action.stock, action.stock.base
MP = base.source.MP
ROOT = Path('artifacts/tt511_departure_control')
PLAN = ROOT/'protocol.json'
CAP = 120


def seal():
    if PLAN.exists():return check()
    ROOT.mkdir(parents=True, exist_ok=True)
    plan = stock.seal();scores = _read(stock.ROOT/'results.json')['roles']['phased']['scores']
    choices, used = [], set()
    for width in ('compact', 'lateral'):
        indices = [i for i,c in enumerate(plan['assessment']) if c['exposure'] == width]
        i = max(indices, key=lambda i:(scores[i], -i))
        path = stock.ROOT/f'streak-{i:02d}-phased.json.gz'
        point = _read(path)['points'][0]
        paid = [j for j,r in enumerate(rally_outcomes(point['events'])) if r['legal']]
        j = paid[min(1, len(paid)-1)]
        choices.append(dict(kind='paid', width=width, source=str(path), point=0, leg=j,
            card=point['card'], shot=point['shot'], expected_legal=True))
        used.add(point['card']['id'])
    for width in ('compact', 'lateral'):
        pool = []
        for i,c in enumerate(plan['assessment']):
            if c['exposure'] != width:continue
            path = stock.ROOT/f'streak-{i:02d}-phased.json.gz'
            for p,point in enumerate(_read(path)['points']):
                if point['card']['id'] in used:continue
                outcome = rally_outcomes(point['events'])
                if not outcome or outcome[-1]['legal']:continue
                leg = len(outcome)-1;offer = point['placements']['delivered'][leg]
                terminal = next((e for e in reversed(point['events']) if e['kind'] == 'point'), {})
                if not offer['near_contact'] or terminal.get('reason') != 'own_half':continue
                pool.append((leg, digest_json([5111204, point['card']['id']]),
                    dict(kind='miss', width=width, source=str(path), point=p, leg=leg,
                        card=point['card'], shot=point['shot'], expected_legal=False)))
        taken = 0
        for _,_,c in sorted(pool, key=lambda z:(z[0],z[1])):
            if c['card']['id'] in used:continue
            used.add(c['card']['id']);choices.append(c);taken += 1
            if taken == 2:break
        if taken != 2:raise ValueError('Need four distinct actually touched own-half faults')
    for i,c in enumerate(choices):c['index'] = i
    files = [Path(__file__), Path(action.__file__), Path(speed.__file__), stock.PLAN, stock.WEIGHTS,
        base.ROOT/'residual.npz', action.body.actuator.board.MAP,
        Path(base.local.partner.__file__), *[Path(c['source']) for c in choices]]
    p = dict(schema='tt511_public_bounded_face_drive_v1', cases=choices,
        pins={str(f):_hash(f) for f in files}, core=1,niceness=6,
        tilt=list(action.THETA), drive=list(action.DRIVE), maximum_suffix_controls=CAP,
        cue='First current even-frame public inward y<-.42,vy<-1,z>.76 in the enrolled real receive; no contact/target timing input.',
        motor='Reconstruct full TT503 target exactly; compose current calibrated face/normal-drive request while bounding nonlinear mapped transverse reference shift8mm, longitudinal18/26mm and per-joint offset. Earlier face ramp y-.42→-.90; drive ramp y-.85→-1.60. Only current x/q/ref and public map enter actuator.',
        gate='Paid controls first under all fixed settings. Admit a setting only if both legal and actually answered controls retained, no transverse same-time center change over15mm at contact, and actual normal angle >=1degree (tilt) or actual public departure-vector effect>=.20m/s (drive) on at least one control. Then test admitted settings on four distinct faults. Need2 distinct real new legal+answered target receives and zero protected loss before any selector or fresh course.',
        fallback='If tilt has no admitted setting OR no two distinct rescues, one normal-drive family is permitted with the same fixed paid/fault roster and bounds. No magnitude/timing sweep beyond these two predeclared families.',
        scoring='Actual referee legal reward incl winner. Powered requires subsequent real far landing. Stop after target powered, natural point, or120 controls; caps are censored and missing departure is absent, not0. Native geometry only audits achieved contact/body, never policy features or reward fit.')
    _write(PLAN,p);print('sealed',[(c['kind'],c['card']['id'],c['leg'])for c in choices],flush=True)
    return p


def check():
    p = _read(PLAN)
    if any(_hash(Path(f)) != h for f,h in p['pins'].items()):raise ValueError('Frozen TT511 input changed')
    return p


def packet(t,x,q,ref,u):
    return dict(t=t,x=None if x is None else x.tolist(),q=q.tolist(),ref=ref.tolist(),u=u.tolist())


def source(case):return _read(Path(case['source']))['points'][case['point']]


def prepare(case):
    a,res = base.source.motor.WORLD[0];cam,rig,stride,lo,hi = res
    original = source(case);a.launch(case['shot'],card=case['card']);a.partner.reset(seed=case['card']['seed'])
    eye = MP.Vision(rig,a.control_dt,raw=True);eye.eye = MP.LearnedOptics(eye.eye,base.source.G.COURSE.OPTIC)
    player = action.Player();ref = np.asarray(_read(base.source.PLAN)['ready']).copy()
    offer = original['placements']['delivered'][case['leg']]
    begin = offer['far_contact']['step']
    stop = original['placements']['delivered'][case['leg']+1]['far_contact']['step'] if case['leg']+1<len(original['placements']['delivered']) else len(original['actions'])
    public = [];commands = []
    for t in range(stop):
        q = a.joints.copy();x = MP.observed(eye,t,cam.capture() if t%2 == 0 else None,q)
        if begin <= t and t%2 == 0 and x is not None and x[4] < -1. and -1.62 < x[1] < -.42 and x[2] > .76:
            snapshot = dict(plant=State(a),color=a.model.geom_rgba.copy(),
                eye=deepcopy(eye,{id(rig):rig}),player=action.clone(player),
                t=t,x=x.copy(),q=q.copy(),ref=ref.copy(),prefix=commands,public=public)
            expected = [e for e in original['events'] if e['time']<=float(a.data.time)+1.e-9]
            if digest_json(a.events) != digest_json(expected):raise ValueError('Actual source physical prefix changed')
            return snapshot
        u = player.command(x,q,ref,stride,lo,hi)
        if not np.array_equal(u,np.asarray(original['actions'][t])):raise ValueError(f"Disabled TT503 command changed {case['card']['id']} at {t}")
        public.append(packet(t,x,q,ref,u));commands.append(u.tolist())
        _,_,done,capped,_ = a.exchange(u,MP.FAR_COMMAND)
        ref = np.clip(ref+stride*u,lo,hi)
        if done or capped:break
    return None


def departure(public,frame):
    fresh = [r for r in public if r['t']%2 == 0 and r['x'] is not None]
    for i in range(max(0,len(fresh)-2)):
        rows = fresh[i:i+3]
        if len(rows)!=3 or any(r['x'][4]<=.7 or r['x'][1]>=0. for r in rows):continue
        pos = np.asarray([r['x'][:3]for r in rows]);times=np.asarray([r['t']/60 for r in rows])
        if np.any(np.diff(pos[:,1])<=0) or max(np.diff(times))>.051:continue
        T=times-times.mean();v=T@pos/(T@T)
        return dict(velocity_world=v.tolist(),velocity_frame=(frame@v).tolist(),
            ticks=[r['t']for r in rows],observed_positions=pos.tolist(),fit_at_mean_time=float(times.mean()))
    return None


def branch(case,snapshot,family,amount):
    a,res=base.source.motor.WORLD[0];cam,rig,stride,lo,hi=res
    snapshot['plant'].restore(a);a.model.geom_rgba[:]=snapshot['color']
    eye=deepcopy(snapshot['eye'],{id(rig):rig});player=action.clone(snapshot['player']);player.configure(family,amount)
    ref=snapshot['ref'].copy();public=[];commands=[];geometry=[]
    old_contacts=a._contacts;blade=a.model.geom('learner_racket').id
    def audit(incoming):
        old_contacts(incoming)
        geometry.append(dict(time=float(a.data.time),center=a.data.geom_xpos[blade].tolist(),
            normal=a.data.geom_xmat[blade].reshape(3,3)[:,2].tolist()))
    wall,cpu=monotonic(),process_time();done=capped=False
    with patch.object(a,'_contacts',audit):
        for t in range(snapshot['t'],snapshot['t']+CAP):
            q=snapshot['q'].copy() if t==snapshot['t'] else a.joints.copy()
            x=snapshot['x'].copy() if t==snapshot['t'] else MP.observed(eye,t,cam.capture() if t%2==0 else None,q)
            u=player.command(x,q,ref,stride,lo,hi)
            public.append(packet(t,x,q,ref,u));commands.append(u.tolist())
            _,_,done,capped,_=a.exchange(u,MP.FAR_COMMAND);ref=np.clip(ref+stride*u,lo,hi)
            outcomes=rally_outcomes(a.events)
            target=outcomes[case['leg']] if len(outcomes)>case['leg'] else None
            if done or capped or target is not None and target['powered']:break
    outcomes=rally_outcomes(a.events);target=outcomes[case['leg']] if len(outcomes)>case['leg'] else None
    placements=a.point_placements();delivered=placements['delivered']
    offer=delivered[case['leg']] if len(delivered)>case['leg'] else None
    result=dict(case=case['index'],id=case['card']['id'],family=family,amount=amount,
        cue=dict(t=snapshot['t'],x=snapshot['x'].tolist(),q=snapshot['q'].tolist(),ref=snapshot['ref'].tolist()),
        prefix_actions=snapshot['prefix'],actions=commands,public=public,moves=player.moves,
        events=list(a.events),placements=placements,target=target,
        target_contact=None if not offer else offer['near_contact'],native_geometry_audit_only=geometry,
        strict_arrival=None if not offer or not offer['near_bounce'] else arrival(a.events,offer),
        expected_arrival=arrival(source(case)['events'],source(case)['placements']['delivered'][case['leg']]),
        departure=departure(public,action.axes(snapshot['x'])),
        censored=not done and not(target is not None and target['powered']),
        ticks=len(commands),cpu_s=process_time()-cpu,wall_s=monotonic()-wall)
    if not amount:
        expected=source(case)
        if commands != expected['actions'][snapshot['t']:snapshot['t']+len(commands)]:raise ValueError('Restored zero branch command changed')
        prefix=[e for e in expected['events']if e['time']<=float(a.data.time)+1.e-9]
        if digest_json(a.events)!=digest_json(prefix):raise ValueError('Restored zero branch physical events changed')
    return result


def geometry_at(result,time):
    rows=result['native_geometry_audit_only'];times=np.array([r['time']for r in rows])
    if not len(rows) or time<times[0] or time>times[-1]:return None
    center=np.array([np.interp(time,times,[r['center'][i]for r in rows])for i in range(3)])
    normal=np.array([np.interp(time,times,[r['normal'][i]for r in rows])for i in range(3)])
    normal/=max(.01,np.linalg.norm(normal));return center,normal


def compare(original,changed):
    frame=action.axes(np.asarray(original['cue']['x']));contact=changed['target_contact']
    metrics=dict(original_legal=bool(original['target']and original['target']['legal']),
        legal=bool(changed['target']and changed['target']['legal']),
        powered=bool(changed['target']and changed['target']['powered']),
        same_incoming=changed['strict_arrival']==original['strict_arrival'],
        touched=contact is not None,maximum_command_delta=max((max(abs(np.asarray(r['actually_issued_delta'])))for r in changed['moves']),default=0.))
    if contact:
        t=contact['time'];a,b=geometry_at(original,t),geometry_at(changed,t)
        if a is not None and b is not None:
            delta=frame@(b[0]-a[0]);angle=np.arccos(np.clip(abs(a[1]@b[1]),-1.,1.))
            metrics.update(transverse_center_change_m=float(np.linalg.norm(delta[:2])),
                longitudinal_center_change_m=float(delta[2]),normal_change_deg=float(np.degrees(angle)))
    if original['departure'] and changed['departure']:
        d=np.asarray(changed['departure']['velocity_frame'])-np.asarray(original['departure']['velocity_frame'])
        metrics['public_departure_delta']=d.tolist();metrics['public_departure_delta_norm']=float(np.linalg.norm(d))
    return metrics


def run():
    p=check();os.sched_setaffinity(0,{1});os.nice(max(0,6-os.getpriority(os.PRIO_PROCESS,0)))
    wall,cpu=monotonic(),process_time();summary=[]
    with speed.fast_court() as backend:
        base.source.motor.worker([1])
        sentinel=speed.measure('phased',14531,'fast',backend);_write(ROOT/'native-reference.json',sentinel)
        with patch.object(base.source.motor.C.core,'draw',base.source.motor.draw),base.local.partner.enabled([]):
            snapshots={}
            for case in p['cases']:
                begin=process_time();snap=prepare(case)
                snapshots[case['index']]=snap
                _write(ROOT/f"prefix-{case['index']}.json.gz",dict(case=case,cue=None if snap is None else snap['t'],
                    public=[]if snap is None else snap['public'],actions=[]if snap is None else snap['prefix'],cpu_s=process_time()-begin))
            for family,settings in (('tilt',action.THETA),('drive',action.DRIVE)):
                viable=[]
                for case in p['cases'][:2]:
                    snap=snapshots[case['index']]
                    if snap is None:continue
                    for amount in settings:
                        path=ROOT/f"case-{case['index']}-{family}-{amount:+.3f}.json.gz"
                        result=branch(case,snap,family,amount);_write(path,result)
                        print('paid',family,amount,case['card']['id'],result['target'],flush=True)
                for amount in settings[1:]:
                    rows=[]
                    for case in p['cases'][:2]:
                        a=ROOT/f"case-{case['index']}-{family}-{0.:+.3f}.json.gz";b=ROOT/f"case-{case['index']}-{family}-{amount:+.3f}.json.gz"
                        if a.exists()and b.exists():rows.append(compare(_read(a),_read(b)))
                    safe=len(rows)==2 and all(r['legal']and r['powered']and r.get('transverse_center_change_m',1.)<=.015 for r in rows)
                    authority=any(r.get('normal_change_deg',0.)>=1. for r in rows) if family=='tilt' else any(r.get('public_departure_delta_norm',0.)>=.20 for r in rows)
                    if safe and authority:viable.append(amount)
                passed=[]
                if viable:
                    for case in p['cases'][2:]:
                        snap=snapshots[case['index']]
                        if snap is None:continue
                        for amount in (0.,*viable):
                            result=branch(case,snap,family,amount)
                            _write(ROOT/f"case-{case['index']}-{family}-{amount:+.3f}.json.gz",result)
                            print('miss',family,amount,case['card']['id'],result['target'],flush=True)
                            if amount and result['target']and result['target']['legal']and result['target']['powered']:passed.append(case['card']['id'])
                summary.append(dict(family=family,admitted_amounts=viable,actual_new_powered_receipts=sorted(set(passed))))
                _write(ROOT/'progress.json',dict(rows=summary))
                if len(set(passed))>=2:break
    _write(ROOT/'acquisition.json',dict(protocol_sha256=_hash(PLAN),rows=summary,
        cpu_s=process_time()-cpu,wall_s=monotonic()-wall,earned_nominal_labels=0))


if __name__=='__main__':
    parser=ArgumentParser();parser.add_argument('mode',choices=('seal','run'));arg=parser.parse_args()
    if arg.mode=='seal':seal()
    else:
        wall,cpu=monotonic(),process_time()
        try:run()
        finally:
            path=ROOT/'attempt-clocks.json';d=_read(path)if path.exists()else dict(segments=[])
            d['segments'].append(dict(cpu_s=process_time()-cpu,wall_s=monotonic()-wall))
            _write(path,d)
