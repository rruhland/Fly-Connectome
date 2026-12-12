"""Complete the fourteen strictly frozen comparisons with historical releases."""
from pathlib import Path
from unittest.mock import patch
import sys


from . import tt1117_rebound_checks as J
from .tt4_transfer_trial import _hash, _read, _write

H, F = J.H, J.F
ROOT = Path('artifacts/tt1118_strict_pairs')
PLAN = ROOT / 'protocol.json'


class Fixed(H.R.Rebound):
    """Use TT1112's immutable gravity even during temporary calculations."""
    g = F.Fixed.g


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    p = _read(H.PLAN)
    files = [Path(__file__), H.PLAN, H.ROOT / 'summary.json', Path(F.__file__), F.PLAN,
             F.ROOT / 'summary.json']
    p['pins'].update({str(f.resolve().relative_to(Path.cwd())): _hash(f) for f in files})
    p.update(roles=['frozen'], method='Complete the strict control after seeing TT1116 and '
             'TT1112 outcomes. Replay TT1112 frozen commands from the eight archived '
             'histories using TT1115 with immutable gravity. Run this same frozen '
             'controller on the other six TT1092 releases. Compare seven-second '
             'survival on all fourteen historical pairs. No fresh releases.',
             gate='Descriptive comparison only. Report paired wins and losses.')
    _write(PLAN, p)


def run():
    p = _read(PLAN)
    assert all(_hash(Path(f)) == h for f, h in p['pins'].items())
    source = _read(H.ROOT / 'summary.json')
    rows = []
    for profile in p['profiles']:
        with H.G.longer_neck():
            w = H.A.V.WristWorld(view='wrist', physics=H.A.asdict(H.P.PROFILES[profile]))
            guard = H.G.audit.audit_cad()
        try:
            for i, seed in enumerate(p['seeds']):
                root, plan, j = (ROOT, PLAN, i) if i < 3 else (F.ROOT, F.PLAN, i-3)
                path = root / f'{profile}-frozen-{j}.json.gz'
                if not path.exists():
                    assert root == ROOT
                    m = Fixed(w.limits, H.W.CENTER, H.W.RISE, 'frozen')
                    z = H.A.episode(w, m, p, seed, 'stamped')
                    _write(path, dict(z, profile=profile, role='frozen', protocol=_hash(plan)))
                z = _read(path)
                assert z['protocol'] == _hash(plan) and z['trial']['seed'] == seed
                with patch.object(H.R, 'Rebound', Fixed):
                    H.verify(z, w.limits, 'frozen')
                if root == ROOT:
                    with patch.object(H.A, 'ROOT', ROOT):
                        H.A.audit(path, guard)
                audit = root / ('audit-' + path.name)
                check = _read(audit)
                assert check['digest'] == _hash(path) and check['score'] == z['trial']['score']
                carry, = [r for r in source['rows'] if r['profile'] == profile
                          and r['i'] == i and r['role'] == 'carry']
                assert _hash(Path(carry['path'])) == carry['digest']
                trained = _read(Path(carry['path']))
                assert trained['before'] == z['before'] == z['after']
                assert trained['trial']['seed'] == seed
                rows.append(dict(profile=profile, i=i, path=str(path), digest=_hash(path),
                                 audit=_hash(audit), score=check['score'], gap=check['blade_gripper_m'],
                                 frozen=z['censored'], carry=carry['survived'], paired=carry['digest']))
                print(profile, i, check['score'], z['censored'], flush=True)
        finally:
            w.close()
    comparison = dict(frozen=sum(r['frozen'] for r in rows), carry=sum(r['carry'] for r in rows),
                      wins=sum(r['carry'] and not r['frozen'] for r in rows),
                      losses=sum(r['frozen'] and not r['carry'] for r in rows))
    _write(ROOT / 'summary.json', dict(protocol=_hash(PLAN), comparison=comparison, rows=rows))
    print(comparison)


if __name__ == '__main__':
    for mode in sys.argv[1:]:
        globals()[mode]()
