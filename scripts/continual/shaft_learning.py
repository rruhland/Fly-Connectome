"""CL956. Learn a scalar correction to the next direct pitch readout."""
from contextlib import contextmanager
import json
from math import radians
from pathlib import Path
from statistics import mean
import sys
from time import process_time
from unittest.mock import patch

from .flex_switch import prior, job
from .flight_error import G, FLIGHT

ROOT = Path('artifacts/cl956_shaft_learning')
ROLES = ('broad', 'requested', 'unit', 'center')
original = job.bind


class Steering:
    """Delayed signed feedback based only on encoders and optical estimates."""

    def __init__(self, role, origin):
        self.role = role
        self.zero = sum(origin[1:4])
        self.pitch = []
        self.views = {}
        self.actions = {}
        self.speed = {}
        self.scale_xx = self.scale_xy = .05**2
        self.policy_xx, self.policy_xy = .038**2, 0.

    def coefficient(self):
        if self.role == 'center':
            return 1/(2*FLIGHT)
        return self.policy_xy/self.policy_xx

    def update(self, encoder, view, effect, note, active):
        j = len(self.pitch)
        self.pitch.append(sum(encoder)-self.zero)
        n = effect['n']
        if not active or not n or self.role == 'center':
            return
        if effect['cue']:
            self.speed.setdefault(n, effect['cue']['rise'])
            return
        if view is None:
            return
        seq = self.views.setdefault(n, [])
        seq.append(float(view['vy']))
        if note and 0 < note['h'] <= 1:
            self.actions[n] = (j, note['h'], note['aim'], float(view['y']), self.coefficient())
        p = n-1
        if len(seq) != 3 or p not in self.actions or p not in self.speed:
            return
        i, h, aim, x, previous = self.actions[p]
        if i+1 >= j:
            return
        angle = (1-h)*self.pitch[i]+h*self.pitch[i+1]
        rise = self.speed[p]
        dv = 2*rise*radians(aim if self.role == 'requested' else angle)
        outgoing = mean(seq)
        self.scale_xx += dv**2
        self.scale_xy += dv*(outgoing-mean(self.views[p]))
        gain = 1. if self.role == 'unit' else min(2., max(.5, self.scale_xy/self.scale_xx))
        duration = 2*rise/G
        residual = x+duration*outgoing
        # An increase in the velocity input asks for a more negative pitch.
        target = previous*x+residual/(duration*gain)
        self.policy_xx += x*x
        self.policy_xy += x*target
        return dict(source=i, flight=p, measured=angle, requested=aim, gain=gain, residual=residual,
                    previous=previous, position=x, target=target, coefficient=self.coefficient())


def bind(engine, g, role):
    send = original(engine, g, 'broad')
    learner = None

    def step(header, obs):
        nonlocal learner
        if header is not None:
            prefix = send(header, obs)
            learner = Steering(role, prefix['origin'])
            return prefix
        v, c = obs['shaft'], learner.coefficient()
        sample = obs if not v else dict(obs, shaft=dict(v, vy=float(v['vy']+c*v['y'])))
        out = send(None, sample)
        lesson = learner.update(out['encoder'], v, out['effect'], out['readout'], out['started'] and not out['stopped'])
        return dict(out, steering=dict(coefficient=c, lesson=lesson))
    return step


@contextmanager
def experiment():
    with patch.multiple(job, ROOT=ROOT, STATE=prior.STATE, ROLES=ROLES, bind=bind):
        yield


def generate(g):
    import cv2
    cv2.setNumThreads(1)
    start = process_time()
    batch = list(job.room.jobs(g))
    sim, run = job.sim, job.run
    model = sim.play.desk.residual.fit(sim.play.desk.residual.pairs()[:4], False)
    cutoff = json.loads(job.pair.host.CAL.read_text())['cutoff_ms']
    rows = []
    with job.room.view(g), job.pair.host.delivery(cutoff), \
            run.study.control.calibrated_engine(job.SCRIPT, (d for _, d in batch for _ in ROLES)) as engine:
        for case, _ in batch:
            with run.exposure_cache.shared():
                for role in ROLES:
                    policy = bind(engine, g, role)
                    with job.pair.stream(policy) as act:
                        r = run.base.issue(run.arguments(case, role), policy, act, model,
                                           59 if case[1] is None else 239)
                    rows.append(r)
                    print(g, r['seed'], role, len(r['contacts']), r['end'], flush=True)
    sim.play.save(job.path(g), rows)
    print('CPU', process_time()-start)


if __name__ == '__main__':
    with experiment():
        generate(int(sys.argv[1]))
