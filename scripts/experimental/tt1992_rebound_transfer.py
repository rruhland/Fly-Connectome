"""Change only TT1970's rebound prior to the wrist table estimate."""
from pathlib import Path
from statistics import mean, median
import sys
from unittest.mock import patch

if __name__ == '__main__':
    sys.setrecursionlimit(5000)

from . import tt1970_wrist_chain as T, tt1991_wrist_rebound as fit
from .tt4_transfer_trial import _hash, _read, _write

B, P, F = T.B, T.P, T.F
ROOT = Path('artifacts/tt1992_rebound_transfer')


def response():
    source = fit.ROOT / 'ungraded.json'
    evidence = _read(source)
    assert evidence['source'] == _hash(Path(fit.__file__))
    values = [r['fits']['shared']['span'] for r in evidence['rows'] if r['fits']['shared']]
    if len(values) < 6:
        raise ValueError('Insufficient wrist-only rebound readings')
    return median(values), _hash(source)


def run():
    ROOT.mkdir(exist_ok=True)
    prior, source = response()
    protocol = _read(T.PLAN)
    assert all(_hash(Path(path)) == value for path, value in protocol['pins'].items())
    nominal = F.audit.survey(_read(F.ROOT / 'survey.json'))
    lens = F.calibrate()['checkpoint']
    lag = B.N.M.lag
    rows = []
    with (P.J.G.longer_neck(), patch.object(P.B.board, 'drawing', P.H.B.drawing),
          P.B.board.builder(P.B.SPEC), patch.object(P.D, 'PROFILES', T.PROFILES),
          patch.object(B.N.M, 'lag', lambda w, a, r: 0. if w is None else lag(w, a, r))):
        guard = P.J.audit.drops.audit_cad()
        for seed, key in T.JOBS:
            w = P.D.make_world(key, view='wrist')
            try:
                w.arena.model.camera(P.B.WRIST_CAMERA).fovy[0] = P.B.FOV
                actor = T.player(nominal, w.limits, lens, 'motor')
                original = actor.bounce.state()
                assert original['e'] == .8 and original['trials'] == 0
                actor.bounce.e = prior
                frozen = actor.bounce.state()
                trial, rgb = T.A.drop(w, actor, seed, 270)
                assert actor.bounce.state() == frozen
                proof = P.D.check_drop(trial, guard)
                baseline_path = T.ROOT / f'{key}-motor.json.gz'
                baseline = _read(baseline_path)
                assert baseline['state'] == original and baseline['delay'] == actor.bounce.delay
                tape = dict(trial=trial, rgb=rgb, proof=proof, history=actor.history,
                            state=frozen, survey=B.survey(nominal),
                            limits=[u.tolist() for u in w.limits])
                path = ROOT / f'{key}-wrist.json.gz'
                _write(path, tape)
                diff = F.audit.compare(baseline, tape)
                row = dict(profile=key, seed=seed, first_difference=diff, wrist=score(tape),
                           assumed=score(baseline), tape=_hash(path), baseline=_hash(baseline_path))
                rows.append(row)
                print(row, flush=True)
            finally:
                w.close()
    _write(ROOT / 'summary.json', dict(rebound=prior, fit=source, rows=rows,
             baseline=_hash(T.PLAN), stats={role: stats(rows, role)
                                            for role in ('wrist', 'assumed')}))


def score(tape):
    trial, proof = tape['trial'], tape['proof']
    awards = [e for e in trial['events'] if e['kind'] == 'bounce']
    assert [e['index'] for e in awards] == [i for i, _ in proof['verified']]
    count = next((i for i, e in enumerate(awards) if e['index'] != i + 1), len(awards))
    return dict(count=count, ticks=trial['ticks'], terminal=trial['reason'],
                rises_mm=[e['rise'] * 1000 for e in awards[:count]], gap_m=proof['gap'])


def stats(rows, role):
    measure = [r[role] for r in rows]
    first = [abs(p['rises_mm'][0] - 120.) for p in measure if p['count']]
    return dict(ten=sum(p['count'] >= 10 for p in measure),
                capped=sum(p['terminal'] is None for p in measure),
                first_mae_mm=mean(first) if len(first) == len(rows) else None)


if __name__ == '__main__':
    run()
