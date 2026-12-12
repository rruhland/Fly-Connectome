"""Fresh TT478 streaks using carried online light-to-joint control."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from statistics import median
from time import process_time
from unittest.mock import patch

import numpy as np

from . import tt1052_wrist_live as live, tt462_streak_match as match
from .tt4_transfer_trial import _read, _write, _hash
from .tt19_view_full_game import digest_json

C = live.course
ROOT = Path('artifacts/tt1054_wrist_streaks')
PLAN = ROOT/'protocol.json'
ROLES = ('wrist','online','fixed')
SEED = 10541212
N = 8


def design(deck=None):
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    if deck is None:
        with patch.multiple(C.source, ROOT=ROOT, N=N, SEED=SEED):
            d, n = C.source.allocate()
    else:
        d, n = deck['deck'], deck['files']
    assert len(d['assessment'])==N
    assert not set(d['fingerprints'].values()).intersection(
        _read(C.source.PLAN)['deck']['fingerprints'].values())
    files = [Path(__file__), Path(match.__file__), Path(C.source.__file__), match.motor.G.FEEDS,
             live.PLAN, C.PLAN, live.player.DEFAULT, C.START]
    pins = {str(f.resolve()): _hash(f) for f in files}
    _write(PLAN, dict(deck=d, seed=SEED, allocator_files=n, pins=pins, roles=ROLES,
        method='Use the TT905 measured release allocator with TT905 excluded. Eight '
        'new assignments alternating compact and lateral. TT1052 wrist only, online '
        'left plus wrist and fixed stereo. Same modified gripper. Separate TT937 '
        'before-confirmation motor memories. Carry each learner across all complete '
        'streaks. Carry two prior TT1051 RGB calibration prefixes, continue optical '
        'calibration only with left plus wrist. TT462 scoring, no cap, preserve '
        'streak after partner losses, end only on a real arm fault.'))


def point(env, role, agent, memory, deck, i, j, count):
    a, camera, wide, rig, nominal, (stride, low, high) = env
    card, shot = match.serve(deck, i, j)
    a.launch(shot, card=card)
    a.partner.reset(seed=card['seed'])
    agent.begin_point()
    sensor = live.begin(role, rig, nominal, memory)
    if role=='fixed':
        sensor = C.replay.W.A.roi.observer(rig, a.control_dt, False, wide)
    ref = np.array(_read(C.S.C.NEAR.source.PLAN)['ready'])
    actions = []
    rgb = sha256()
    counter = match.PointCounter(count)
    for t in range(a.max_steps):
        q = a.joints.copy()
        if role=='fixed':
            x = sensor.step(t,wide,q)[1]
        else:
            x = live.observe(role,sensor,t,q,a,camera,wide,rgb)
        u = agent.step(x,q,ref)
        actions.append(u.tolist())
        end, cap, info = C.O.advance(a,u)
        assert not cap
        ref = np.clip(ref+stride*u, low, high)
        counter.observe(info['events'])
        for event in info['events']:
            if event['kind']=='legal_return':
                agent.on_return(int(event['side']))
                if event['side']==1 and counter.count%10==0 and counter.count>count:
                    print(role, i, j, 'playing', counter.count, flush=True)
        if end:
            break
    paid = counter.finish()
    if paid['reason']=='arm_fault':
        agent.on_arm_failure()
    assert not agent.waiting
    return dict(card=card, shot=shot, point_index=j, actions=actions, events=list(a.events),
                placements=digest_json(a.point_placements()),
                rgb=(sensor.K if role=='fixed' else rgb).hexdigest(), **paid)


def path(role, i):
    return ROOT/f'{role}-{i:02}.json.gz'


def run(core, roles):
    p = _read(PLAN)
    for f in (PLAN, live.PLAN, C.PLAN):
        assert all(_hash(Path(k))==h for k,h in _read(f)['pins'].items())
    with C.world(core) as env:
        env[0].max_steps = 1000000
        agent = live.player.OnlinePlayer()
        for role in roles:
            agent.restore(live.player.DEFAULT)
            memory = C.eye.Registration(_read(C.START) if role!='fixed' else None)
            for i in range(N):
                before = process_time()
                f = path(role,i)
                if f.exists():
                    rec = _read(f)
                    assert rec['protocol']==_hash(PLAN) and rec['complete']
                    assert rec['before']==digest_json([agent.memory.state(),memory.checkpoint()])
                    assert match.verify_stream(rec,p['deck'],i)==rec['returns']
                    agent.restore(rec['end'])
                    memory = C.eye.Registration(rec['registration'])
                    continue
                rec = dict(protocol=_hash(PLAN),index=i,role=role,points=[],returns=0,
                           before=digest_json([agent.memory.state(),memory.checkpoint()]),complete=False)
                while not rec['complete']:
                    with C.S.C.NEAR.local.partner.enabled([]):
                        row = point(env,role,agent,memory,p['deck'],i,len(rec['points']),rec['returns'])
                    rec['points'].append(row)
                    rec.update(complete=row['reason']=='arm_fault',returns=row['closing_count'])
                assert match.verify_stream(rec,p['deck'],i)==rec['returns']
                rec.update(end=agent.checkpoint(),registration=memory.checkpoint(),cpu=process_time()-before)
                _write(f,rec)
                print(role,i,'complete',rec['returns'],len(rec['points']),round(rec['cpu'],1),flush=True)


def report():
    p = _read(PLAN)
    results = {}
    for role in ROLES:
        games = [_read(path(role,i)) for i in range(N)]
        assert all(g['protocol']==_hash(PLAN) and g['complete'] for g in games)
        scores = [match.verify_stream(g,p['deck'],i) for i,g in enumerate(games)]
        results[role] = dict(scores=scores,median=median(scores),total=sum(scores),
                             zeros=scores.count(0),files=[_hash(path(role,i)) for i in range(N)])
        print(role,scores,median(scores),sum(scores),flush=True)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),results=results))


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('stage',choices=('design','run','report'))
    parser.add_argument('--core',type=int,default=3)
    parser.add_argument('--roles',nargs='+',choices=ROLES,default=ROLES)
    args = parser.parse_args()
    if args.stage=='run':
        run(args.core,args.roles)
    else:
        globals()[args.stage]()
