"""Two-camera SO-101 benchmark. Simulator only. No motor bus or USB access."""
from argparse import ArgumentParser
from contextlib import ExitStack, closing
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np
from . import first_drop_benchmark as design, drop_silhouette, drop_views


def install(world, profile):
    """Use a rectified pinhole with the optical transform relative to the gripper."""
    import mujoco
    from scripts.experimental.tt29_vision import matrix, Rig
    arena = world.arena
    arena.width, arena.height = 640,480
    m = arena.model
    lens = m.camera('tt19_wrist')
    board = m.body('learner_wrist_camera')
    mount = m.body('learner_wrist_camera_mount')
    assert lens.bodyid[0]==board.id and board.parentid[0]==mount.id
    assert mount.parentid[0]==m.body('learner_gripper').id
    np.testing.assert_allclose(mount.pos,0.)
    np.testing.assert_allclose(matrix(mount.quat),np.eye(3))
    if profile:
        p = json.loads(profile.read_text())
        if p['image_size']!=[640,480] or p['accepted'] is not True:
            raise ValueError('Expected accepted 640 by 480 wrist calibration')
        R = np.array(p['rotation'],float)
        np.testing.assert_allclose(R.T@R,np.eye(3),atol=1.e-6)
        if np.linalg.det(R)<0 or not 0<p['rectified_fov']<180:
            raise ValueError('Invalid lens')
        local = matrix(board.quat).T
        lens.pos[:] = local@(np.array(p['offset'])-board.pos)
        mujoco.mju_mat2Quat(lens.quat,np.ascontiguousarray(local@R).ravel())
        lens.fovy[0] = p['rectified_fov']
    rig = Rig.from_arena(arena)
    world._wrist = rig.wrist
    world._lenses = {'left':rig.fixed['left']}


def locate(world,frames):
    from scripts.experimental import tt1061_wrist_bounce as rgb
    from .ball_color import automatic
    left = world._lenses['left']
    wrist = world._wrist.at(world.arena.joints)
    enabled = getattr(world,'enabled','both')
    def detect(key):
        return automatic(frames[key]) or drop_silhouette.ball(frames[key])
    a = detect('left') if enabled!='wrist' else None
    b = detect('wrist') if enabled!='outside' else None
    stereo = rgb.hybrid(left,wrist,a,b)
    if stereo is not None:
        return stereo,'both'
    if a is not None:
        return rgb.monocular(left,a),'outside'
    if b is not None:
        return rgb.monocular(wrist,b),'wrist'
    return None,'missing'


def observe(world,history,images,views):
    frames = world.rgb()
    for name in ('left','wrist'):
        assert frames[name].shape==(480,640,3)
        images.update(frames[name].tobytes())
    pos,mode = locate(world,frames)
    views.append(mode)
    history.append(pos)
    if len(history)<2 or pos is None or history[-2] is None:
        return None
    return np.r_[pos,(pos-history[-2])*30]


def certify(verify,tape):
    # The referee can see a jaw or handle before a simultaneous final blade touch.
    contacts = [e['time'] for e in tape['events'] if e['kind']=='contact']
    if len(verify.impacts)==len(contacts):
        return verify.check(tape)
    from scripts.experimental.tt1063_bounce_replay import Audit
    terminal = tape['events'][-1]
    assert terminal['kind']=='point' and terminal['reason']=='drop'
    assert [v['start'] for v in verify.impacts]==contacts+[terminal['time']]
    assert all(t<terminal['time'] for _,t in verify.paid)
    a = verify.court
    others = [int(g) for c in a.data.contact if c.efc_address>=0 and verify.ball in c.geom
              for g in c.geom if g!=verify.ball]
    assert verify.blade in others
    assert terminal['collider'] in [a._collider_names[g] for g in others if g!=verify.blade]
    unpaid = verify.impacts.pop()
    return dict(Audit.check(verify,tape),unpaid=unpaid,terminal_geoms=others)


def evaluate(a,b,guard,case,player,reissue,cap=design.CAP):
    from scripts.experimental import tt1091_simultaneous_contact as witness
    from scripts.experimental.tt1060_bounce_world import CENTER
    offset,velocity = case.start()
    def prepare(world):
        arena = world.arena
        def release():
            arena.ball[:] = CENTER+offset
            arena.velocity[:] = velocity
        with patch.object(arena,'_opening',release):
            world.reset(case.seed)
    prepare(a)
    lag = case.condition()[1]
    pending,positions,history = {},[],[]
    views = []
    images = sha256()
    for t in range(cap):
        start = perf_counter_ns()
        if t%2==0:
            pending[t+lag] = observe(a,positions,images,views)
        x = pending.pop(t,None)
        q = a.arena.joints[:5].copy()
        before = perf_counter_ns()
        u = player(x,q)
        stop = perf_counter_ns()
        history.append([None if x is None else x.tolist(),q.tolist(),stop-start,stop-before])
        if a.step(np.r_[u,0.]):
            break
    tape = a.record()
    prepare(b)
    verify = witness.Simultaneous(b.arena,guard)
    verify.geometry()
    with patch.object(b.arena,'_contacts',verify.watch):
        for i,(row,cmd) in enumerate(zip(history,tape['actions'],strict=True)):
            x,q = row[:2]
            np.testing.assert_array_equal(q,b.arena.joints[:5])
            actual = reissue(None if x is None else np.array(x),np.array(q))
            np.testing.assert_array_equal(cmd,np.r_[actual,0.])
            done = b.step(cmd)
            assert not done or i+1==len(history)
    assert tape==b.record()
    invalid = bool(verify.nearest is None or verify.nearest[2]<=0 or verify.blade_gap<=0)
    proof = (dict(invalid='clearance',nearest=verify.nearest,blade_gripper_m=verify.blade_gap)
             if invalid else certify(verify,tape))
    raw = design.consecutive(tape['events'])
    reads = [i for i,v in enumerate(history) if v[0] is not None]
    times = np.array([v[2:] for v in history])/1.e6
    stats = dict(moved=bool(np.any(tape['actions'])),credited=0 if invalid else raw,raw=raw,invalid=invalid,censored=not bool(tape['reason']),
                 ticks=len(history),first_read=min(reads,default=None),reads=len(reads),
                 first_action=next((i for i,u in enumerate(tape['actions']) if any(u)),None),
                 policy_p99_ms=float(np.percentile(times[:,1],99)),late=int(sum(times[:,0]>1000/60)))
    return dict(stats=stats,views=views,history=history,tape=tape,proof=proof,pair_sha256=images.hexdigest())


def run(args):
    sys.setrecursionlimit(6000)
    from scripts.experimental import tt1063_bounce_replay as audit,tt1065_rotary_transfer as body
    from scripts.experimental import tt1064_clear_grasp as neck,tt1060_bounce_world as physics
    from . import achieved_drop as base
    files = {Path(__file__),Path(design.__file__),Path(drop_silhouette.__file__),Path(drop_views.__file__),Path(base.__file__),body.MODEL,base.optical.DATA}
    files.update(Path(m.__file__) for m in (base.table,base.table.study,base.table.study.skill,
                 base.actor,base.actor.motor,base.w.world,base.w.detector,base.response,neck,audit,physics,body))
    arm = body.Arm()
    policies = base.models(arm,files)
    with np.load(base.optical.DATA) as z:
        factor,n = base.response.learn(z)
    args.output.mkdir(exist_ok=True,parents=True)
    seed = 32810000
    cases = design.switches(seed) if args.mode=='stream' else design.first_cases(seed)
    if args.mode=='check':
        cases = [r for r in cases if r.code in ('0000','1111') and r.release in (0,1)]
    camera = args.mode=='views'
    if camera:
        if args.index is None or not 0<=args.index<len(drop_views.RIGS):
            raise ValueError('Use a camera index from 0 to 6')
        rig = list(drop_views.RIGS)[args.index]
        cases = [c for c in cases if (c.code,c.release) in (('0000',0),('1111',2))]
    elif args.index is not None:
        if args.mode=='stream':
            raise ValueError('Keep the stream in order')
        cases = [cases[args.index]]
    roles = design.ROLES+(('reset',) if args.mode=='stream' else ())
    if camera:
        roles = ('table','hold') if args.index==0 else ('table',)
    state = {}
    summaries = []
    pins = {str(p.resolve().relative_to(Path.cwd())):base.digest(p) for p in files}
    for j,case in enumerate(cases):
        settings,_ = case.condition()
        with ExitStack() as stack:
            with neck.longer_neck():
                guard = audit.audit_cad()
                a,b = [stack.enter_context(closing(
                       base.w.world.WristWorld(view='hybrid',physics=settings))) for _ in range(2)]
            for world in (a,b):
                install(world,args.profile)
                if camera:
                    drop_views.configure(world,drop_views.RIGS[rig])
                assert not any(v['inside'] for v in audit.shell_vertices(guard,world.arena))
            stack.enter_context(patch.object(base.w.venue,'BALL_ORANGE',base.w.WHITE))
            records = {}
            for role in roles:
                kind = {'table':'online','reset':'online','no_impact_prior':'online',
                        'cold_motor':'cold'}.get(role,role)
                def build():
                    if kind=='hold':
                        return lambda x,q: np.zeros(5)
                    initial = state.get(role,policies[kind])
                    return base.Player(arm,np.asarray(a.limits),1.8 if role=='no_impact_prior' else factor,initial).step
                act,repeat = build(),build()
                result = evaluate(a,b,guard,case,act,repeat,180 if camera else design.CAP)
                if args.mode=='stream' and kind in ('online','cold') and role!='reset':
                    model = act.__self__.model
                    model.reset()
                    state[role] = kind,model
                records[role] = result
                print(case.code,case.release,role,result['stats'],flush=True)
            assert all(r['history'][0][:2]==records['table']['history'][0][:2] for r in records.values())
            scores = {k:v['stats'] for k,v in records.items()}
            entry = dict(case=asdict(case),scores=scores)
            if camera:
                entry['rig'] = rig
                entry['setup'] = asdict(drop_views.RIGS[rig])
            summaries.append(entry)
            out = args.output/f'{args.mode}-{j:03}-{case.code}-{case.release}.json.gz'
            if camera:
                out = out.with_name(rig+'-'+out.name)
            base._write(out,dict(**entry,records=records,pins=pins,impact=factor,examples=n,
                                 calibrated=bool(args.profile),profile_sha256=base.digest(args.profile) if args.profile else None))
    if args.index is None:
        scores = [r['scores'] for r in summaries]
        report = dict(cases=summaries,stats={k:design.summary([r[k] for r in scores]) for k in roles},
                      contrasts={k:design.contrast(scores,'table',k) for k in roles[1:]})
        if args.mode=='stream':
            report['curve'] = design.learning_curve(scores)
        if args.mode=='grid':
            cells = {(c.code,c.release):row for c,row in zip(cases,scores,strict=True)}
            report['specificity'] = {k:design.specificity(cells,k) for k in ('cold_motor','no_impact_prior')}
        base._write(args.output/f'{args.mode}.json',report)


if __name__=='__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['check','grid','stream','views'])
    p.add_argument('output',type=Path)
    p.add_argument('--profile',type=Path)
    p.add_argument('--index',type=int)
    run(p.parse_args())
