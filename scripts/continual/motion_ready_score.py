"""CL1503. Paired empty returns from archived CL1175 public histories."""
from argparse import ArgumentParser
from contextlib import contextmanager
import gzip
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import resource
from statistics import mean, median
import subprocess

import numpy as np

from . import motion_quality as motion, motion_ready as controller
from .motion_ready import STEP

ROOT = Path('artifacts/cl1503_motion_ready')
BRIDGE = Path(controller.__file__).with_suffix('.cjs')
ROLES = ('original', 'fast', 'straight', 'frozen', 'online', 'exchange')


def cpu():
    def cost(who):
        t = resource.getrusage(who)
        return t.ru_utime+t.ru_stime
    return cost(resource.RUSAGE_SELF)+cost(resource.RUSAGE_CHILDREN)


@contextmanager
def actuator():
    with subprocess.Popen(['node', str(BRIDGE)], text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        def send(data):
            proc.stdin.write(json.dumps(data, allow_nan=False)+'\n')
            proc.stdin.flush()

        def fork(prefix, sign, alternate, actor=None):
            send(dict(prefix=prefix, sign=sign, alternate=alternate, fork=bool(actor)))
            if actor:
                for _ in range(46):
                    send(actor.action(json.loads(proc.stdout.readline())))
            return json.loads(proc.stdout.readline())

        try:
            yield fork
        finally:
            if proc.poll() is None:
                send(None)
                assert proc.wait(timeout=30) == 0


def blade(x, t, last):
    """Read dense sampled center positions. Units are mm and seconds."""
    assert len(t) == 991 and abs(t[-1]) < 1.e-9
    d = np.linalg.norm(np.diff(x, axis=0), axis=1)*1000
    speeds = d/np.diff(t)
    windows = []
    for j in range(30, 43):
        a, b = 22*j, 22*(j+3)
        assert abs(t[b]-t[a]-.1) < 1.e-9
        windows.append([float(sum(d[a:b])), float(max(speeds[a:b]))])
    path, speed = map(max, zip(*windows))
    return dict(path=path, speed=speed, flag=bool(path > 1 or speed > 50),
                residual=float(sum(d[22*last:])), windows=windows)


def measure(world, seq, start, goal):
    u = np.array([start]+[t['issued'] for t in seq[:-1]])
    q = np.array([t['measured'] for t in seq])
    change = np.diff(u, axis=0)
    assert abs(change).max() <= 2*STEP and abs(u).max() <= 3 and (u[30:] == goal).all()
    assert (change*(u[-1]-u[0]) >= 0).all()
    last = int(max(np.flatnonzero(np.any(change, axis=1)), default=-1))+1
    for i, row in enumerate(seq[:-1], -45):
        world.advance(i, row['steps'])
        if i == -16:
            # Post hoc explanation only. Measure stored elastic displacement
            # and velocity at the deadline before any later window is graded.
            modes = [dict(w=f.omega, d=f.decay, x=f.offset*gain*1000, v=f.speed*gain*1000)
                     for f, gain in world.flex.modes]
    clock = np.array(world.times[-991:])
    frames = [world.sample(t) for t in clock]
    flex = blade([world.rig.face(x) for x in frames], clock, last)
    rigid = blade([x.base for x in frames], clock, last)
    def quality(signal):
        return motion.score(np.arange(len(signal))/30, signal, motion.AXES)
    tail = q[30:]
    outside = np.maximum(tail.max(axis=0)-np.maximum(tail[0], tail[-1]),
                         np.minimum(tail[0], tail[-1])-tail.min(axis=0))
    enc = np.asarray([t['encoder'] for t in seq])
    return dict(blade=flex, rigid=rigid, last=last, measured=quality(q), issued=quality(u),
                diagnostic=dict(modes=modes, encoder_changes=int(np.count_nonzero(np.diff(enc[30:], axis=0)))),
                overshoot=outside.tolist(), target=(u[:31]/STEP).astype(int).tolist())


def replay(g, rows, estimates, truth, issue):
    from . import soft_mount as run, blade_sessions as tools, play_settling as learn
    play = run.play
    alternate = play.job.run.alternate(g)
    sign = rows[0]['sign']
    receipts = [t for r in rows for t in learn.test.hold.old.chain(r)]
    commands = [t['issued'] for t in receipts]
    tape = issue(commands, sign, alternate)
    assert [t['measured'] for t in tape] == [t['measured'] for t in receipts]
    taps = learn.test.impulses(rows[0]['warm'])
    cursor = 0
    data = []
    with run.setup(g):
        for r, item in zip(rows, run.offers(g), strict=True):
            (key, level, angle, j), place, wrist, offset = item
            assert r['seed'] == key['seed'] and j == r['offer'] and r['sign'] == sign
            with play.view(g, key, place, wrist, offset), play.previous.ready.panel.mount(angle, level):
                rig, _ = play.sim.motor.prior.rig_for(key['mode'], key['flex'])
                if not cursor:
                    world = play.sim.play.desk.World(rig, key['seed'], 'empty')
                    world.flex = tools.Response(tools.TOOLS[g])
                    world.times[0] = 0.
                world.rig = rig
                at = cursor+len(r['warm'])+len(r['idle'])
                while cursor < at:
                    world.advance(cursor, tape[cursor]['steps'])
                    cursor += 1
                goal = r['prefix']['origin']
                history = [(t['encoder'], t['issued']) for t in tape[max(0, at-90):at]]
                models = dict(online=estimates[g][j]['accumulate'], frozen=estimates[g][j]['initial'],
                              exchange=estimates[(g+1)%4][j]['accumulate'])
                cases = {}
                for name in ROLES:
                    if name == 'original':
                        seq = tape[at:at+46]
                        assert all(v['issued'] == goal for v in seq[30:45])
                    else:
                        actor = controller.Return(goal, history, fast=name == 'fast',
                                                  model=models.get(name), taps=taps)
                        seq = issue(commands[:at], sign, alternate, actor)
                    assert seq[0]['encoder'] == tape[at]['encoder']
                    assert seq[0]['measured'] == tape[at]['measured']
                    w = play.sim.play.desk.World(rig, key['seed'], 'empty')
                    play.transfer(world, w, -1.5)
                    w.flex = deepcopy(world.flex)
                    result = measure(w, seq, commands[at-1], goal)
                    if name == 'original':
                        expected = [[v['path'], v['speed']] for v in truth[r['seed']]]
                        np.testing.assert_allclose(result['blade']['windows'], expected, atol=1.e-6, rtol=0)
                    cases[name] = result
                data.append(dict(seed=r['seed'], group=g, offer=j, held=level is None, models=models,
                                 roles=cases))
                for _ in range(30+len(r['trace'])):
                    world.advance(cursor, tape[cursor]['steps'])
                    cursor += 1
    assert cursor == len(tape)
    return data


def collect():
    from . import soft_mount as run, play_settling as learn, blade_sessions
    source = run.ROOT/'results.json'
    doc = json.loads(source.read_text())
    truth = {r['seed']: r['recovery']['blade']['windows']
             for r in doc['groups']['wide']+doc['waits']['wide']}
    files = [ROOT/'PROTOCOL.md', source, Path(controller.__file__), BRIDGE,
             Path(motion.__file__), Path(__file__), Path(learn.__file__), Path(learn.test.__file__),
             Path(learn.test.hold.__file__), Path(learn.test.predictor.__file__), Path(learn.fit.__file__), Path(learn.fit.camera.__file__),
             Path(blade_sessions.__file__), Path(run.__file__), Path(run.play.__file__),
             Path(run.play.sim.play.desk.__file__), Path(run.play.sim.play.desk.optics.__file__),
             *[run.path(g) for g in range(4)],
             *[BRIDGE.with_name(name+'.cjs') for name in ('recall_plant', 'recorded_motion', 'repeat_settling')]]
    pins = {str(f.resolve().relative_to(Path.cwd())): sha256(f.read_bytes()).hexdigest() for f in files}
    for g in range(4):
        path = str(run.path(g))
        assert pins[path] == doc['pins'][path]
    histories = [[r for r in learn.sim.play.read(run.path(g)) if r['role'] == 'wide'] for g in range(4)]
    estimates = [learn.history(rows, rows[0]['start_response']) for rows in histories]
    for g, history in enumerate(histories):
        assert learn.test.predictor.lesson(history[0]) == estimates[g][0]['initial']
    rows = []
    with actuator() as issue:
        for g, group in enumerate(histories):
            rows.extend(replay(g, group, estimates, truth, issue))
            print('Completed group', g, flush=True)
    assert len(rows) == len(truth) == 36 and {r['seed'] for r in rows} == set(truth)
    return dict(pins=pins, rows=rows, cpu=cpu())


def summary(rows):
    """Use the intersection of moving examples when comparing active rates."""
    out = {}
    for name in ROLES:
        trials = [r['roles'][name] for r in rows]
        metrics = dict(last=mean(v['last'] for v in trials),
                       overshoot=np.max([v['overshoot'] for v in trials], axis=0).tolist())
        for part in ('rigid', 'blade'):
            peak = [t[part]['path'] for t in trials]
            metrics[part] = dict(mean=mean(peak), worst=max(peak),
                                 speed=max(t[part]['speed'] for t in trials),
                                 residual=median(t[part]['residual'] for t in trials),
                                 flags=[r['seed'] for r in rows if r['roles'][name][part]['flag']])
        for key in ('measured', 'issued'):
            metrics[key] = {}
            for axis in (*motion.AXES, 'arm'):
                moving = [r['roles'][name][key][axis] for r in rows
                          if all(v[key][axis]['speed'] is not None for v in r['roles'].values())]
                def mid(field):
                    return median(x[field] for x in moving) if moving else None
                metrics[key][axis] = dict(n=len(moving), speed=mid('speed'), jerk=mid('jerk_per_speed'),
                                          reversals=sum(t[key][axis]['reversals'] for t in trials),
                                          path=sum(t[key][axis]['path_deg'] for t in trials))
                if axis == 'arm':
                    metrics[key][axis]['concurrent'] = mid('concurrent')
        out[name] = metrics
    return out


def grade(rows):
    scores = summary(rows)
    groups = [summary([r for r in rows if r['group'] == g]) for g in range(4)]
    first = summary([r for r in rows if not r['offer']])
    diffs = {}
    for name in ROLES:
        if name == 'online':
            continue
        d = [g[name]['blade']['mean']-g['online']['blade']['mean'] for g in groups]
        paired = [(r['roles'][name], r['roles']['online']) for r in rows]
        cleared = set(scores[name]['blade']['flags'])-set(scores['online']['blade']['flags'])
        added = set(scores['online']['blade']['flags'])-set(scores[name]['blade']['flags'])
        delta = [a['blade']['path']-b['blade']['path'] for a, b in paired]
        diffs[name] = dict(less=sum(x > 1.e-8 for x in delta), more=sum(x < -1.e-8 for x in delta),
                           changed=sum(a['target'] != b['target'] for a, b in paired),
                           cleared=sorted(cleared), added=sorted(added), omit_best=(sum(d)-max(d))/3)
    online, original = scores['online'], scores['original']
    a, b = online['measured']['arm'], original['measured']['arm']
    checks = dict(
        mean=all(online['blade']['mean'] <= .85*scores[k]['blade']['mean'] for k in ('original', 'straight')),
        controls=all(online['blade']['mean'] < scores[k]['blade']['mean'] for k in ('fast', 'frozen', 'exchange')),
        robust=all(diffs[k]['omit_best'] > 0 for k in ('frozen', 'straight')),
        flags=bool(diffs['original']['cleared']) and not diffs['original']['added'],
        worst=online['blade']['worst'] <= original['blade']['worst'],
        rigid=not set(online['rigid']['flags'])-set(original['rigid']['flags']),
        turns=a['reversals'] <= b['reversals'], jerk=a['jerk'] <= b['jerk'], speed=a['speed'] >= .9*b['speed'])
    return dict(scores=scores, groups=groups, first=first, differences=diffs, checks=checks, passed=all(checks.values()))


def diagnostic(rows):
    """Compute the envelope from the actual modal state after the last write."""
    out = {}
    for name in ROLES:
        cases = []
        for r in rows:
            v = r['roles'][name]
            # The free solution of CL714 Flex has initial displacement x and
            # velocity v if the gripper stays still. No added rollout or action.
            amplitudes = [float(np.hypot(m['x'], (m['v']+m['d']*m['x'])/m['w']))
                          for m in v['diagnostic']['modes']]
            path, speed = v['blade']['windows'][0]
            cases.append(dict(seed=r['seed'], amplitudes=amplitudes,
                              late=v['blade']['flag'] and path <= 1 and speed <= 50,
                              quiet=v['diagnostic']['encoder_changes'] == 0))
        out[name] = dict(late=[c['seed'] for c in cases if c['late']],
                         quiet=sum(c['quiet'] for c in cases), cases=cases)
    return out


def report(rows):
    return dict(grade(rows), diagnostic=diagnostic(rows))


def check(data):
    for name, digest in data['pins'].items():
        assert sha256(Path(name).read_bytes()).hexdigest() == digest, name
    assert report(data['rows']) == data['report']
    assert len(data['rows']) == 36
    for r in data['rows']:
        targets = {k: np.array(v['target']) for k, v in r['roles'].items()}
        for k, t in targets.items():
            assert np.array_equal(t[[0, -1]], targets['original'][[0, -1]])
            assert abs(np.diff(t, axis=0)).max() <= 2 and abs(t).max()*STEP <= 3
            assert np.all(np.diff(t, axis=0)*(t[-1]-t[0]) >= 0)
            if k in ('frozen', 'online', 'exchange'):
                assert r['roles'][k]['last'] == r['roles']['straight']['last']
        if not r['offer']:
            np.testing.assert_array_equal(targets['frozen'], targets['online'])


def main():
    parser = ArgumentParser()
    parser.add_argument('--replay', action='store_true', help='Rebuild every actuator and blade history')
    parser.add_argument('--record', action='store_true', help='Record a new replay in an empty results directory')
    args = parser.parse_args()
    archive = ROOT/'results.json.gz'
    if args.record or args.replay:
        data = collect()
        data['report'] = report(data['rows'])
        check(data)
        if args.record:
            with archive.open('xb') as out:
                out.write(gzip.compress(json.dumps(data, allow_nan=False).encode(), mtime=0))
    stored = json.loads(gzip.decompress(archive.read_bytes()))
    check(stored)
    if args.replay:
        assert all(stored[k] == data[k] for k in ('report', 'pins', 'rows'))
    print(stored['report']['checks'])
    for k, v in stored['report']['scores'].items():
        print(k, v['blade'], v['measured']['arm'])
    print('CPU seconds including children', round(cpu(), 3))


if __name__ == '__main__':
    main()
