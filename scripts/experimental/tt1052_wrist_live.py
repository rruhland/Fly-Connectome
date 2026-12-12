"""Paired starts with one moved camera and an independent wrist-only deployment."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from time import process_time

import numpy as np

from . import so101_online as player, tt1051_wrist_course as course
from .tt4_transfer_trial import _read, _write, _hash
from .tt19_view_full_game import digest_json
from .tt29_vision import Rig

ROOT = Path('artifacts/tt1052_wrist_live')
PLAN = ROOT/'protocol.json'
E = course.eye
ROLES = ('online', 'wrist', 'fixed', 'stale', 'mono', 'empty')
CAP = 2


class WristOnly:
    """One wrist RGB exposure at 30 Hz plus the encoders.

    Carry the extrinsic calibration from the two earlier practice trajectories.
    Resolve range with known ball size and successive moving-camera rays in
    the TT29 flight fitter. No simultaneous external image in deployment.
    """

    def __init__(self, nominal, memory):
        self.nominal, self.memory = nominal, memory
        self.vision = E.Vision(Rig({}, self), 1/60, raw=True)

    def at(self, q):
        return self.memory.at(self.nominal.at(q))

    def step(self, tick, image, q):
        frames = None if image is None else dict(wrist=image)
        return E.observed(self.vision, tick, frames, q)


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    indices = list(range(10, 16))
    files = [Path(__file__), Path(player.__file__), player.DEFAULT, course.START,
             course.PLAN, *(course.game(i) for i in indices)]
    pins = {str(p.resolve().relative_to(Path.cwd())): _hash(p) for p in files}
    _write(PLAN, dict(pins=pins, roles=ROLES, test=indices, cap=CAP,
        method='Six historical TT905 first points on the re-aimed opaque gripper rig. '
        'Each arm retains the learned standard motor and carries its own scoreboard '
        'updates. Stop at the second legal arm return or actual point end. No serve '
        'credit. Common TT478 opening requests. Later flights can diverge. '
        'Online uses left and wrist, starting with two TT1051 practice prefixes. '
        'Wrist deploys one RGB only with calibration carried from that same practice. '
        'Fixed uses the original left and right on this body. Stale uses nominal TT93 '
        'wrist orientation and left. Mono uses only left. Empty starts each point '
        'with nominal orientation and enables calibration using that point alone.'))


def begin(role, rig, nominal, memory):
    if role == 'fixed':
        return course.replay.W.A.roi.V.Interleaved(rig, 1/60, False).base
    if role == 'wrist':
        return WristOnly(nominal, memory)
    return E.WristVision(rig.fixed['left'], None if role=='mono' else nominal, course.OPTIC,
                         memory=None if role=='empty' else memory, learn=role in ('online','empty'))


def observe(role, sensor, t, q, a, camera, wide, rgb):
    if role == 'wrist':
        image = a.render_wrist() if t%2==0 else None
        if image is not None:
            rgb.update(image.tobytes())
        return sensor.step(t, image, q)
    frames = None
    if not t%2:
        if role in ('fixed','mono'):
            frames = wide.capture()
            if role=='mono':
                frames = {'left': frames['left']}
        else:
            frames = course.capture(camera)
        for image in frames.values():
            rgb.update(image.tobytes())
    if role == 'fixed':
        return E.observed(sensor, t, frames, q)
    return sensor.step(t, frames, q)


def live(env, role, i, agent, memory):
    a, camera, wide, rig, nominal, (stride, low, high) = env
    pt = course.point(i)
    sensor = begin(role, rig, nominal, memory)
    rgb = sha256()
    started = process_time()
    ref = np.array(_read(course.S.C.NEAR.source.PLAN)['ready'])
    actions, trace, awards = [], [], []
    score = 0
    with course.S.C.NEAR.local.partner.enabled([]):
        agent.begin_point()
        a.launch(pt['shot'], card=pt['card'])
        a.partner.reset(seed=pt['card']['seed'])
        for t in range(a.max_steps):
            q = a.joints.copy()
            x = observe(role, sensor, t, q, a, camera, wide, rgb)
            u = agent.step(x, q, ref)
            actions.append(u.tolist())
            # Log evaluator state only after issuing the command.
            trace.append(dict(t=t, q=q.tolist(), evaluation=np.r_[a.ball, a.velocity].tolist(),
                              estimates={role: None if x is None else x.tolist()}))
            end, cap, info = course.O.advance(a, u)
            assert not cap
            ref = np.clip(ref+stride*u, low, high)
            for event in info['events']:
                if event['kind']=='legal_return':
                    side = int(event['side'])
                    awards.append([t,side])
                    agent.on_return(side)
                    score += int(side==1 and len(awards)>1)
            if end or score>=CAP:
                break
        else:
            raise RuntimeError('Point did not terminate')
        if end and agent.waiting:
            agent.on_arm_failure()
    assert score == max(0, sum(side == 1 for _, side in awards) - 1)
    return dict(role=role, index=i, launch=pt['card']['id'], rgb=rgb.hexdigest(),
                events=digest_json(a.events), awards=awards, score=score, capped=score==CAP,
                actions=actions, trace=trace, stats=course.evaluate(trace)[role],
                cpu=process_time()-started)


def run(core, roles):
    p = _read(PLAN)
    assert all(_hash(Path(f)) == h for f,h in p['pins'].items())
    upstream = _read(course.PLAN)
    assert all(_hash(Path(f)) == h for f,h in upstream['pins'].items())
    assert set(roles).issubset(p['roles'])
    with course.world(core) as env:
        agent = player.OnlinePlayer()
        for role in roles:
            agent.restore(player.DEFAULT)
            memory = E.Registration(_read(course.START) if role in ('online','wrist') else None)
            records = []
            for i in p['test']:
                r = live(env, role, i, agent, memory)
                print(role, i, r['score'], r['awards'], r['stats'], flush=True)
                records.append(r)
                _write(ROOT/f'{role}.json.gz', dict(protocol=_hash(PLAN), records=records,
                                                    registration=memory.checkpoint()))


def report():
    p = _read(PLAN)
    stats = {}
    for role in p['roles']:
        path = ROOT/f'{role}.json.gz'
        data = _read(path)
        records = data['records']
        assert data['protocol']==_hash(PLAN)
        assert [r['index'] for r in records]==p['test']
        scores = [r['score'] for r in records]
        stats[role] = dict(scores=scores, openings=sum(v>0 for v in scores), total=sum(scores),
                           controls=sum(len(r['actions']) for r in records), sha256=_hash(path))
    print(stats)
    _write(ROOT/'summary.json', dict(protocol=_hash(PLAN), stats=stats))


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('stage', choices=('design','run','report'))
    parser.add_argument('--core', type=int, default=3)
    parser.add_argument('--roles', nargs='+', choices=ROLES, default=ROLES)
    args = parser.parse_args()
    if args.stage == 'run':
        run(args.core, args.roles)
    else:
        globals()[args.stage]()
