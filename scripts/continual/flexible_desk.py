"""CL714. Closed-loop rendered desk simulation. No device or real motor interface."""
from bisect import bisect_right
from contextlib import contextmanager
from dataclasses import replace
import json
import math
from pathlib import Path
import subprocess
import sys
from time import process_time
import numpy as np
from . import desk_cameras as optics, sensor_residual as residual, motion_quality as quality

ROOT = Path('artifacts/cl714_flexible_desk')
INTERVAL = 1./30
ROLES = ('direct', 'mean', 'hold')


@contextmanager
def engine():
    with subprocess.Popen(['node', 'scripts/continual/flexible_motor.cjs'], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, text=True) as motor:
        def step(role, sample):
            motor.stdin.write(json.dumps(dict(role=role, sample=sample), allow_nan=False)+'\n')
            motor.stdin.flush()
            return json.loads(motor.stdout.readline())
        try:
            yield step
        finally:
            motor.stdin.close()
            assert motor.wait() == 0


class Vision:
    """Side view along the shaft and local height. No access to scenes or contacts."""
    def __init__(self):
        self.reference = []
        self.lock = None
        self.previous = None
        self.released = False

    def observe(self, view, wrist):
        ball, face, t = view['ball'], view['face'], view['stamp']
        if self.lock is None:
            if ball and face and wrist and abs(ball[0]-face[0]) < .75*face[2]:
                self.reference.append([*face[:2], ball[2], ball[1], wrist[1]])
            else:
                self.reference.clear()
            if len(self.reference) >= 5:
                self.lock = np.median(self.reference, axis=0)
            return
        if not ball:
            self.previous = None
            return
        u, v, r, held, arm = self.lock
        # Held size establishes scale. A later size error never substitutes for position.
        if not .50*r < ball[2] < 1.85*r:
            self.previous = None
            return
        y = .020*(ball[0]-u)/r
        z = .020*(v-ball[1])/r
        prev = self.previous
        self.previous = (t, y, z)
        if prev is None or not 0 < t-prev[0] <= .085:
            return
        vy, vz = (y-prev[1])/(t-prev[0]), (z-prev[2])/(t-prev[0])
        if wrist and wrist[1] > arm+5 and ball[1] > held+.6*r and vz < -.28:
            self.released = True
        return dict(y=y, z=z, vy=vy, vz=vz, released=self.released)


class World:
    def __init__(self, rig, seed, kind):
        self.rig = rig
        self.kind = kind
        rng = np.random.default_rng(seed)
        self.start = np.array([*rng.uniform(-.013, .013, 2), rng.uniform(.18, .255)])
        self.velocity = np.r_[rng.uniform(-.055, .055, 2), 0.]
        self.elasticity = rng.uniform(.68, .86)
        self.ball = self.start.copy()
        self.flex = optics.Flex(*optics.oscillator())
        self.times = [-1.]
        self.frames = [optics.Frame(self.start, np.zeros(3), np.eye(3), self.start)]
        self.hits = []
        self.end = None

    def sample(self, t):
        if t > self.times[-1]+1.e-9:
            raise ValueError('Unavailable exposure')
        return self.frames[max(0, bisect_right(self.times, t)-1)]

    def advance(self, i, steps):
        for f, gravity, *pose in steps:
            t = (i+f)*INTERVAL
            prev = self.frames[-1]
            dt = t-self.times[-1]
            base, n = np.asarray(pose[:3]), np.asarray(pose[3:])
            x = optics.unit(np.cross([0., 1., 0.], n))
            rotation = np.column_stack((x, np.cross(n, x), n))
            bend = self.flex.advance(dt, (base[2]-prev.base[2])/dt)
            current = optics.Frame(None, base, rotation, self.start, bend)
            if self.kind == 'carry':
                self.ball = self.start - optics.UP*min(.10, .6*max(0., t))
                current = replace(current, fingers=self.ball)
            elif i >= 0 and self.kind == 'drop' and self.end is None:
                self.move(dt, gravity, prev, current, t)
            self.frames.append(replace(current, ball=self.ball.copy() if self.end is None else None))
            self.times.append(t)

    def move(self, dt, gravity, previous, current, t):
        before, face = map(self.rig.face, (previous, current))
        n, n0 = current.rotation[:, 2], previous.rotation[:, 2]
        gap0 = (self.ball-before) @ n0-.026
        if gravity:
            self.velocity[2] -= 9.81*INTERVAL/20
        self.ball = self.ball+self.velocity*dt
        delta = self.ball-face
        gap = delta @ n-.026
        if self.hits:
            last = self.hits[-1]
            last['rise'] = max(last['rise'], self.ball[2]-last['z'])
        if gap0 >= 0 > gap:
            radius = np.linalg.norm(delta-n*(delta@n))
            if radius > .076:
                self.end = 'edge'
                return
            speed = ((face-before)@n - delta@(n-n0))/dt
            approach = self.velocity @ n-speed
            if approach < 0:
                self.ball += n*(1.e-8-gap)
                self.velocity -= n*((1+self.elasticity)*approach)
                if self.hits and t-self.hits[-1]['time'] < .045:
                    self.end = 'settled'
                    return
                self.hits.append(dict(time=t, speed=speed, radius=radius, z=self.ball[2],
                                      outgoing=self.velocity.tolist(), rise=0.))
        if self.ball[2] < -.08:
            self.end = 'below'


def episode(step, model, seed, kind, role, flexible):
    rig = optics.Rig() if flexible else optics.Rig(pitch_gain=0., blade_gain=0., mount_gain=0.)
    world = World(rig, seed, kind)
    player, error = Vision(), residual.History()
    streams = [optics.Stream(rig, optics.Sensor(), bool(k), seed+k) for k in range(2)]
    draws = [np.random.default_rng(seed+k) for k in (21, 22)]
    times = [-.475+r.uniform(0., .032) for r in draws]
    wrist = None
    trace, large, first, seen, missing = [], 0, None, 0, 0
    for i in range(-15, 46):
        t = i*INTERVAL
        sample = None
        for k, cost in ((1, .001), (0, .009)):
            while times[k]+cost <= t:
                stamp = times[k]
                row = streams[k].read(stamp, world.sample)
                times[k] += (.048 if draws[k].random() < .088 else .032)
                if k:
                    wrist = row
                    continue
                arm = wrist['ball'] if wrist and t-wrist['stamp'] <= .068 else None
                if player.lock is not None:
                    ball, face = row['ball'], row['face']
                    ratio = ball[2]/player.lock[2] if ball else None
                    gap = (face[1]-ball[1])/player.lock[2] if face and ball else None
                    x = error.observe(stamp, gap, ratio)
                    if ball:
                        scale, _ = model.predict('local', x, ratio, bool(arm))
                        row['ball'] = (*ball[:2], scale*player.lock[2])
                        large += int(scale > 1.45)
                seen += 1
                missing += int(row['ball'] is None)
                sample = player.observe(row, arm)
        result = step(role if i == -15 else None, sample)
        if first is None and any(result['issued']):
            first = i
        trace.append(dict(t=i, q=result['measured'], u=result['issued'], packet=sample,
                          stopped=result['stopped']))
        world.advance(i, result['steps'])
    good = [v['rise'] >= .045 and v['speed'] > .05 for v in world.hits]
    prefix = next((i for i, ok in enumerate(good) if not ok), len(good))
    def report(key):
        return quality.score(np.arange(len(trace))*INTERVAL, np.array([r[key] for r in trace]),
                             quality.AXES)['arm']
    return dict(seed=seed, kind=kind, role=role, flex=flexible, active=prefix,
                contacts=world.hits, end=world.end, locked=player.lock is not None,
                trigger=next((r['t'] for r in trace if r['packet'] and r['packet']['released']), None),
                write=first, motion=next((r['t'] for r in trace if max(map(abs, r['q']))>=.17), None),
                expired=next((r['t'] for r in trace if r['stopped']), None),
                settled=max(abs(v) for r in trace[-5:] for v in r['q']) < .35,
                peak_flex_mm=max(abs(r.flex) for r in world.frames)*1000*rig.blade_gain,
                images=seen, missing=missing, large=large, command=report('u'), actual=report('q'), trace=trace)


def run(index):
    import cv2
    cv2.setNumThreads(1)
    model = residual.fit(residual.pairs()[:4], False)
    data = []
    start = process_time()
    with engine() as step:
        for kind in (['drop', 'still'] if index == 0 else ['drop', 'carry'] if index == 1 else ['drop']):
            for flexible in (False, True):
                for role in ROLES if kind == 'drop' else ROLES[:2]:
                    trial = episode(step, model, 71401+index, kind, role, flexible)
                    print(index, kind, flexible, role, trial['active'], trial['write'], flush=True)
                    data.append(trial)
    (ROOT/f'case-{index}.json').write_text(json.dumps(data, allow_nan=False, separators=(',', ':'))+'\n')
    print('Python CPU', process_time()-start)


if __name__ == '__main__':
    run(int(sys.argv[1]))
