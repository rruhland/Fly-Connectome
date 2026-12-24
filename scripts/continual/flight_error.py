"""CL866. Learn error in the requested lateral effect from two consecutive flights."""
from concurrent.futures import ProcessPoolExecutor
import json
from math import radians, sqrt
from pathlib import Path
from time import process_time
from . import body_diversity as donor

run, sim = donor.run, donor.sim
ROOT = Path('artifacts/cl866_flight_error')
SCALE = Path('artifacts/cl666_motion_frame/results.json')
G = -json.loads(SCALE.read_text())['symmetric'][0][3]
JUMP = 2*sqrt(2*G*.16)
FLIGHT = JUMP/G
ROLES = ('original', 'center', 'learn', 'both', 'reverse')


class Error:
    """Only the public side mark and the actor's own estimates enter this memory."""
    def __init__(self, role):
        assert role in ROLES
        self.role = role
        self.mass = 2
        self.total = 0.
        self.flight = 0
        self.estimates = []
        self.pending = None

    def request(self, obs):
        view = obs['shaft']
        bias = self.total/self.mass
        if self.role == 'reverse':
            bias *= -1
        elif self.role not in ('learn', 'both'):
            bias = 0.
        if not view:
            return obs, None
        center = view['y']/(2*FLIGHT) if self.role in ('center', 'both', 'reverse') else 0.
        changed = dict(view, vy=view['vy']+center+bias)
        return dict(obs, shaft=changed), dict(center=center, bias=bias)

    def receive(self, obs, out):
        now, view = obs['now'], obs['shaft']
        effect, note = out['effect'], out['readout']
        n = effect['n']
        label = None
        if n != self.flight:
            assert n == self.flight+1
            self.pending = (now, self.estimates) if self.estimates else None
            self.estimates = []
            self.flight = n
        if self.pending:
            t, previous = self.pending
            if now-t > .085 or effect['cue']:
                self.pending = None
            elif view:
                predicted = sum(previous)/len(previous)
                err = view['vy']-predicted
                label = dict(predicted=predicted, actual=view['vy'], residual=err, samples=len(previous))
                self.total += err
                self.mass += 1
                self.pending = None
        if n and view and note and not effect['cue']:
            self.estimates.append(float(view['vy'])+JUMP*radians(note['aim']))
        return label


def wrap(engine, role):
    model = Error(role)

    def step(header, obs):
        if header is not None:
            return engine(header, obs)
        packet, term = model.request(obs)
        out = engine(None, packet)
        out['flight_error'] = dict(input=term, label=model.receive(obs, out))
        return out
    return step


def path(g):
    return ROOT/f'part-{g}.json.gz'


def last(case):
    return 119 if case[1] is not None else 59


def generate(g):
    import cv2
    cv2.setNumThreads(1)
    start = process_time()
    batch = list(donor.room.jobs(g))
    model = sim.play.desk.residual.fit(sim.play.desk.residual.pairs()[:4], False)
    cutoff = json.loads(donor.pair.host.CAL.read_text())['cutoff_ms']
    originals = iter(r for r in sim.play.read(donor.path(g)) if r['role'] == 'broad')
    rows = []
    with (donor.room.view(g), donor.pair.host.delivery(cutoff),
          run.study.control.calibrated_engine(donor.SCRIPT, (d for c, d in batch for _ in ROLES)) as engine):
        for (case, d), old in zip(batch, originals, strict=True):
            with run.exposure_cache.shared():
                for k in ROLES:
                    with donor.pair.stream(wrap(engine, k)) as act:
                        r = run.base.issue(run.arguments(case, k), donor.bind(engine, g, 'broad'),
                                           act, model, last(case))
                    if k == 'original':
                        trace = json.loads(json.dumps(r['trace'], allow_nan=False))
                        for t in trace:
                            del t['flight_error']
                        assert trace == old['trace'][:len(trace)]
                    rows.append(r)
                    print(g, r['seed'], k, len(r['contacts']), r['end'], flush=True)
    sim.play.save(path(g), rows)
    return process_time()-start


if __name__ == '__main__':
    start = process_time()
    with ProcessPoolExecutor(4) as pool:
        print('CPU', sum(pool.map(generate, donor.room.ROOMS))+process_time()-start)
