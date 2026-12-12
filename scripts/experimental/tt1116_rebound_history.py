"""Wrist-only historical challenge. No unplayed releases."""
from pathlib import Path
from unittest.mock import patch
import sys

import numpy as np

from . import tt1115_rebound_error as R
from .tt4_transfer_trial import _read, _write, _hash

S = R.S
A, W, G, P = S.A, S.W, S.G, S.P
ROOT = Path('artifacts/tt1116_rebound_history')
PLAN = ROOT / 'protocol.json'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    p = _read(S.PLAN)
    p['seeds'] = _read(A.PLAN)['seeds'] + p['seeds']
    files = [Path(__file__), Path(R.__file__), S.PLAN, S.ROOT / 'summary.json']
    p['pins'].update({str(f.resolve().relative_to(Path.cwd())): _hash(f) for f in files})
    p.update(roles=['carry', 'frozen', 'cold'],
             method='TT1092-93 three releases, then TT1094 four releases, in each of '
                    'two prior settings. TT1094 with the TT1115 optical response '
                    'update, fresh player per drop, same gripper mount, vision '
                    'and motor. Run carry first. Frozen is identical to the '
                    'TT1094 frozen player, with no memory changes. Reuse the '
                    'last four frozen tapes per profile after exact command '
                    'reconstruction. Cold has no TT arm, lag or restitution '
                    'experience, as in TT1094. Audit physical awards by replay.',
             gate='Proceed to controls only with at least 10/14 carry survivals. '
                  'Look for at least two more than both frozen and cold over '
                  'the same seven-second comparison. Historical only.')
    _write(PLAN, p)


def player(limits, role):
    cold = role == 'cold'
    arm = S.K.Nominal if cold else S.M.T.A.Arm
    delay = (lambda *args: 0.) if cold else S.M.lag
    with patch.object(S.M.T.A, 'Arm', arm), patch.object(S.M, 'lag', delay):
        yield R.Rebound(limits, W.CENTER, W.RISE, 'empty' if cold else role)


def verify(z, limits, role):
    for m in player(limits, role):
        assert m.state() == z['before']
        for j, (row, command) in enumerate(zip(z['history'], z['trial']['actions'], strict=True)):
            t, x, q, ref = row
            m.age = j-t
            assert x is None or (j-t == 2 and t % 2 == 0)
            u = m.step(None if x is None else np.array(x), np.array(q), np.array(ref))
            assert u.tolist() == command
        assert m.state() == z['after']
        if role == 'frozen':
            assert z['before'] == z['after']
        else:
            assert m.hits == z['observed']


def paths(profile, role, i):
    if role == 'frozen' and i >= 3:
        return S.ROOT / f'{profile}-frozen-{i-3}.json.gz', S.PLAN
    return ROOT / f'{profile}-{role}-{i}.json.gz', PLAN


def run(*roles):
    p = _read(PLAN)
    assert all(_hash(Path(f)) == h for f, h in p['pins'].items())
    if any(r != 'carry' for r in roles):
        assert sum(_read(paths(a, 'carry', i)[0])['censored']
                   for a in p['profiles'] for i in range(len(p['seeds']))) >= 10
    for profile in p['profiles']:
        with G.longer_neck():
            w = A.V.WristWorld(view='wrist', physics=A.asdict(P.PROFILES[profile]))
            guard = G.audit.audit_cad()
        try:
            for role in roles:
                assert role in p['roles']
                for i, seed in enumerate(p['seeds']):
                    path, plan = paths(profile, role, i)
                    if not path.exists():
                        assert plan == PLAN
                        for m in player(w.limits, role):
                            z = A.episode(w, m, p, seed, 'stamped')
                        z.update(profile=profile, role=role, protocol=_hash(PLAN))
                        _write(path, z)
                    z = _read(path)
                    assert z['protocol'] == _hash(plan) and z['trial']['seed'] == seed
                    print(profile, role, i, z['trial']['ticks'], z['trial']['score'],
                          z['trial']['reason'], flush=True)
                    verify(z, w.limits, role)
                    with patch.object(A, 'ROOT', path.parent):
                        A.audit(path, guard)
        finally:
            w.close()


def report(*roles):
    rows = []
    p = _read(PLAN)
    for role in roles:
        for profile in p['profiles']:
            for i, seed in enumerate(p['seeds']):
                path, plan = paths(profile, role, i)
                audit = path.parent / ('audit-' + path.name)
                z, proof = _read(path), _read(audit)
                assert z['protocol'] == _hash(plan) and z['trial']['seed'] == seed
                assert proof['digest'] == _hash(path) and proof['score'] == z['trial']['score']
                rows.append(dict(profile=profile, role=role, i=i, path=str(path), digest=_hash(path),
                                 audit=_hash(audit), score=proof['score'], ticks=z['trial']['ticks'],
                                 survived=z['censored'], updates=z['after']['trials'],
                                 gap=proof['blade_gripper_m']))
        print(role, sum(r['survived'] for r in rows if r['role'] == role))
    _write(ROOT / 'summary.json', dict(protocol=_hash(PLAN), rows=rows))


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
