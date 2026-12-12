"""Replay held-out two-phase movements with native camera and joint feedback."""
from functools import partial
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch

import numpy as np

from . import tt1270_two_phase as P, tt1246_joint_transfer as native
from .tt4_transfer_trial import _hash, _read, _write

R, S, T, O = P.R, P.S, P.T, P.O
ROOT = Path('artifacts/tt1271_pulse_replay')
PLAN = ROOT / 'protocol.json'
SIGNS = (0, 1, -1)


def lessons():
    cfg = _read(P.SCORES)
    assert cfg['protocol'] == _hash(P.PLAN)
    result = []
    for i, h in cfg['files'].items():
        f = P.ROOT / f'practice-{int(i):02}.json.gz'
        assert _hash(f) == h
        result.append(_read(f))
    return result


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    rows = P.check()
    scores = lessons()
    policies = _read(P.POLICIES)
    assert policies['scores'] == _hash(P.SCORES)
    for r in rows:
        if r['active']:
            assert policies['policies'][str(r['launch'])] == P.decide(scores, r['launch'])
    files = [Path(__file__), Path(native.__file__), P.PLAN, P.SCORES, P.POLICIES]
    _write(PLAN, dict(pins={str(p.resolve().relative_to(Path.cwd())): _hash(p) for p in files},
        method='TT1270 native test as specified in its plan. TT1246 replay harness '
        'with its extra joint bias set to zero. Require original command and '
        'award agreement, arrival and native reissue of all branches. Preserve '
        'inactive archived strokes. No inference about subsequent exchanges.'))


def replay(arena, m, r, pulse):
    pt, w, mem = P.history(r)
    assert P.enabled(w['pre'])
    k = r['leg']
    target = O.A.receipts.arrival(pt['events'], pt['placements']['delivered'][k])
    case = dict(r, arrival=target)
    branches = []
    with T.course(arena), P.PANELS[r['panel']].S.enabled(arena), S.C.NEAR.local.partner.enabled([]):
        state = R.setup(arena, pt, w, 0)
        assert state[-1] == w['pre']
        for sign in SIGNS:
            policy = partial(P.Select, pulse=sign * np.asarray(pulse))
            with patch.object(T, 'Select', policy):
                b = native.trial(arena, m, state, pt, case, mem, np.zeros(6), sign)
            assert b['replay']['commands'] == R.digest_json(b['tape'])
            branches.append(b)
    return branches


def evaluate(rows, choices):
    S.C.worker([1])
    arena = S.M.WORLD[0][0]
    arena.max_steps = 1000000
    m = T.motor('prior')
    outcomes = []
    for i, r in enumerate(rows):
        chosen = choices.get(str(i))
        y = [r['paid']] * 3
        report = dict(i=i, index=chosen and chosen['index'], outcomes=y)
        if chosen:
            path = ROOT / f'case-{i:02}.json.gz'
            if not path.exists():
                start = process_time()
                branches = replay(arena, m, r, chosen['pulse'])
                _write(path, dict(i=i, choice=chosen, protocol=_hash(PLAN),
                                  branches=branches, cpu=process_time()-start))
            v = _read(path)
            assert v['protocol'] == _hash(PLAN) and v['choice'] == chosen and v['i'] == i
            y = [b['replay']['legal'] for b in v['branches']]
            assert y[0] == r['paid']
            report.update(outcomes=y, digest=_hash(path), cpu=v['cpu'])
            print(i, chosen['index'], y, round(v['cpu'], 2), flush=True)
        outcomes.append(report)
    return outcomes


def summary(outcomes):
    y = np.array([r['outcomes'] for r in outcomes])
    saved = (~y[:, :1] & y).sum(0).tolist()
    lost = (y[:, :1] & ~y).sum(0).tolist()
    count = y.sum(0).tolist()
    ok = saved[1] >= 2 and lost[1] == 0 and count[1] > count[2]
    return dict(saved=saved, lost=lost, count=count, advance=ok)


def run():
    assert all(_hash(Path(f)) == h for f, h in _read(PLAN)['pins'].items())
    rows = P.check()
    policies = _read(P.POLICIES)['policies']
    choices = {str(i): policies[str(r['launch'])] for i, r in enumerate(rows) if r['active']}
    early = [r for r in rows if r['panel'] == 1189]
    outcomes = evaluate(early, choices)
    results = {'1189': summary(outcomes)}
    if results['1189']['advance']:
        outcomes = evaluate(rows, choices)
        results['1251'] = summary(outcomes[len(early):])
    _write(ROOT / 'summary.json', dict(protocol=_hash(PLAN), outcomes=outcomes, results=results))
    print(results)


if __name__ == '__main__':
    for action in sys.argv[1:]:
        globals()[action]()
