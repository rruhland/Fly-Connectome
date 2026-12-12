"""Learn effective rebound from optical height error after each commanded stroke."""
from dataclasses import asdict
from pathlib import Path
from statistics import mean
import sys
import time
from unittest.mock import patch

import numpy as np

from . import tt1321_rebound_only as R
from .tt4_transfer_trial import _hash, _read, _write

A, F = R.A, R.F
J, B, H, D = A.J, A.B, A.H, A.D
ROOT = Path('artifacts/tt1445_launch_error')
PLAN = ROOT/'protocol.json'
SOURCES = {'soft': R.ROOT, 'firm': R.C.ROOT}
PHYSICS = {'soft': R.S.SOFT, 'firm': A.PHYSICS}


class Launch(F.Face):
    def __init__(self, limits, center, rise):
        super().__init__(limits, center, rise, 'frozen')

    def adapt(self):
        # At sight six, estimate departure speed by energy, avoiding a
        # derivative of the paddle position and the exact instant of impact.
        _, _, i = self.before
        p, v = F.J.D.M.T.ballistic(self.h, self.g)
        level = self.memory[i][2] + .026
        out = np.sqrt(max(0., v[2]**2 + 2*self.g*(p[2]-level)))
        # If a stroke launches too high, increase effective restitution
        # so the next stroke asks for less upward drive.
        down = max(.5, -self.before[0])
        aim = np.sqrt(2*self.g*self.rise)
        drive = np.clip((aim-self.e*down)/(1+self.e), -.04, .38)
        gain = 1/max(1.5, min(4., self.trials+1.5))
        error = (out-aim)/(down+drive)
        self.e = float(np.clip(self.e+gain*np.clip(error, -.25, .25), .35, 1.2))
        self.hits.append([self.t, float(out), float(down), self.e])
        self.trials += 1
        self.before = None


def source(k, i, arm):
    return SOURCES[k]/str(i)/f'wrist-{arm}.json.gz'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    pins = _read(R.PLAN)['pins']
    jobs = []
    for i in range(4):
        for k, d in SOURCES.items():
            jobs.append([k, i, _read(d/'protocol.json')['seeds'][i]])
            for arm in ('carry', 'frozen'):
                f = source(k, i, arm)
                pins[str(f)] = _hash(f)
    for f in [Path(__file__), Path(R.__file__), R.PLAN, R.C.PLAN]:
        pins[str(f.resolve().relative_to(Path.cwd()))] = _hash(f)
    _write(PLAN, dict(pins=pins, jobs=jobs, cap=115, target=A.W.RISE,
        method='Historical pilot. Interleave TT1321 and TT1298 releases. '
        'Fresh TT1290 state each time. Compare absolute rise error in mm on '
        'flights 2-5 with prior adaptive and frozen arms. Require matched '
        'launch. Stop for CPU budget. Continue investigation only with at '
        'least 2 pairs per profile and 10% lower mean vs adaptive on both '
        'profiles, without early drops.'))


def run(slot):
    start = time.process_time()
    plan = _read(PLAN)
    assert all(_hash(Path(f)) == h for f, h in plan['pins'].items())
    state = _read(A.END)['end']
    assert state['bounce']['trials'] == 0
    with (J.G.longer_neck(), patch.object(B.board, 'drawing', H.B.drawing),
          B.env(int(slot)) as (venue, hardware), B.board.builder(B.SPEC),
          patch.object(F, 'Face', Launch)):
        assert hardware == _read(H.pilot.ROOT/'summary.json')['hardware']
        guard = J.audit.drops.audit_cad()
        longest = 0
        for k, i, seed in plan['jobs']:
            then = time.process_time()
            if then-start+longest > 95:
                break
            with patch.object(D, 'PROFILES', {'coupled': PHYSICS[k]}):
                w = D.make_world('coupled', view='wrist')
                try:
                    A.X.U.configure(w, venue)
                    m = A.player(w, venue[3], 'wrist', state, 'carry')
                    assert m.checkpoint() == state
                    tape, rgb = A.drop(w, m, seed, plan['cap'])
                    proof = D.check_drop(tape, guard)
                    _write(ROOT/f'{k}-{i}.json.gz', dict(protocol=_hash(PLAN), before=state,
                        after=m.checkpoint(), trial=tape, rgb=rgb, proof=proof, hits=m.bounce.hits))
                finally:
                    w.close()
            now = time.process_time()
            longest = max(longest, now-then)
            print(k, i, tape['score'], round(now-start, 2), flush=True)


def analyze():
    plan = _read(PLAN)
    assert all(_hash(Path(f)) == h for f, h in plan['pins'].items())
    rows = []
    for k, i, seed in plan['jobs']:
        f = ROOT/f'{k}-{i}.json.gz'
        if not f.exists():
            break
        z = _read(f)
        assert z['protocol'] == _hash(PLAN)
        assert z['before'] == _read(A.END)['end']
        assert z['after']['table'] == z['before']['table']
        assert z['after']['bounce']['trials'] == len(z['hits'])
        samples = [z, _read(source(k, i, 'carry')), _read(source(k, i, 'frozen'))]
        flights = [R.S.P.flights(d) for d in samples]
        for d, b in zip(samples, flights):
            assert d['before'] == z['before']
            t = d['trial']
            assert t['physics'] == asdict(PHYSICS[k]) and t['seed'] == seed
            assert t['view'] == 'wrist' and d['proof']['gap'] > 0
            assert t['events'][:2] == z['trial']['events'][:2]
            assert b and b[0]['rise'] == flights[0][0]['rise']
            n = int(np.ceil(60*b[0]['launch_time']))
            assert t['actions'][:n] == z['trial']['actions'][:n]
        errors = [[abs(b['rise']-plan['target'])*1000 for b in group[1:5]] for group in flights]
        rows.append(dict(profile=k, seed=seed, digest=_hash(f), errors_mm=errors,
                         mae_mm=[mean(e) if e else None for e in errors],
                         full=z['trial']['reason'] is None and z['trial']['ticks']==plan['cap']))
    avg = {}
    passed = True
    for k in SOURCES:
        group = [r for r in rows if r['profile']==k]
        if len(group)<2 or not all(r['full'] and all(len(e)==4 for e in r['errors_mm']) for r in group):
            passed = False
            continue
        avg[k] = [mean(r['mae_mm'][j] for r in group) for j in range(3)]
        passed &= avg[k][0] <= .9*avg[k][1]
    return dict(protocol=_hash(PLAN), order=['launch','carry','frozen'], rows=rows,
                average_mm=avg, passed=passed)


def report():
    out = analyze()
    _write(ROOT/'summary.json', out)
    print(out['average_mm'], out['passed'])


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
