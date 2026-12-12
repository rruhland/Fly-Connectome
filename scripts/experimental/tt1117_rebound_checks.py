"""Post-hoc checks for TT1116, independent of changing the movement commands."""
from pathlib import Path
from statistics import mean
import sys

import numpy as np

from . import tt1116_rebound_history as H, tt1112_strict_frozen as F
from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path('artifacts/tt1117_rebound_checks')
PLAN = ROOT / 'protocol.json'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    p = _read(H.PLAN)
    files = [Path(__file__), H.PLAN, Path(F.__file__), F.PLAN, F.ROOT/'summary.json']
    p['pins'].update({str(f.resolve().relative_to(Path.cwd())): _hash(f) for f in files})
    _write(PLAN, dict(pins=p['pins'], profiles=p['profiles'], seeds=p['seeds'],
        method='Descriptive checks designed after seeing the first few TT1116 '
               'outcomes. For every fitted optical rebound after the first, '
               'evaluate the initial and updated inverse response maps on '
               'the same inferred incoming velocity, pitch, roll and vertical '
               'command. Use only preceding updates, with no evaluation on the '
               'contact that established an estimate. Report absolute deviations '
               'of predicted outgoing velocities in m/s. These errors condition '
               'on a retrospective two-arc fit and are not trajectory forecasts. '
               'For TT1094 releases compare the original, strict frozen TT1112 '
               'and TT1116 movement results on the same releases.'))


def predict(v, tilt, drive, e, bias):
    z = drive + e * (drive - v[2])
    return np.r_[v[:2] + (z - v[2]) * (tilt - bias), z]


def errors(z):
    """Compare both response estimates on exactly the same shots."""
    e0 = e = z['before']['e']
    bias0 = bias = np.zeros(2)
    base, learned = [], []
    trials = 0
    for _, incoming, observed, tilt, direction, drive, effective in z['observed']:
        v, w, tilt, direction = map(np.asarray, [incoming, observed, tilt, direction])
        assert effective == (w[2] - drive) / (drive - v[2])
        np.testing.assert_array_equal(direction, (w[:2] - v[:2]) / (w[2] - v[2]))
        if trials:
            base.append(abs(w - predict(v, tilt, drive, e0, bias0)))
            learned.append(abs(w - predict(v, tilt, drive, e, bias)))
        if 0 < effective < 1.35:
            e += .25 * np.clip(effective - e, -.3, .3)
            bias = np.clip(bias + .25 * (tilt - bias - direction), -.04, .04)
            trials += 1
    assert (trials, e, bias.tolist()) == (
        z['after']['trials'], z['after']['e'], z['after']['bias'])
    n = len(base)
    return dict(n=n,
                initial=np.mean(base, axis=0).tolist() if n else None,
                learned=np.mean(learned, axis=0).tolist() if n else None)


def report():
    p = _read(PLAN)
    assert all(_hash(Path(f)) == h for f, h in p['pins'].items())
    summary = _read(H.ROOT / 'summary.json')
    assert summary['protocol'] == _hash(H.PLAN)
    rows = []
    for r in summary['rows']:
        if r['role'] != 'carry':
            continue
        path = Path(r['path'])
        assert _hash(path) == r['digest']
        z = _read(path)
        i, profile = r['i'], r['profile']
        row = dict(profile=profile, i=i, digest=_hash(path), errors=errors(z),
                   new=r['survived'], ticks=r['ticks'], bounces=r['score'])
        if i >= 3:
            for role, source, name in [('old', H.S, 'carry'), ('strict', F, 'frozen')]:
                file = source.ROOT / f'{profile}-{name}-{i-3}.json.gz'
                other = _read(file)
                assert other['protocol'] == _hash(source.PLAN)
                assert other['trial']['seed'] == z['trial']['seed'] == p['seeds'][i]
                receipt = _read(source.ROOT / ('audit-' + file.name))
                assert receipt['digest'] == _hash(file) and receipt['score'] == other['trial']['score']
                assert other['before'] == z['before']
                row[role] = dict(digest=_hash(file), ticks=other['trial']['ticks'],
                                 bounces=receipt['score'], survived=other['censored'])
        rows.append(row)
    assert len(rows) == len(p['seeds']) * len(p['profiles'])
    mean_errors = {
        key: [mean(r['errors'][key][axis] for r in rows if r['errors']['n'])
              for axis in range(3)] for key in ['initial', 'learned']}
    paired = [r for r in rows if 'strict' in r]
    survival = {k: sum(r[k]['survived'] for r in paired) for k in ['old', 'strict']}
    survival['new'] = sum(r['new'] for r in paired)
    print('TT1094 releases', survival, 'mean errors', mean_errors)
    _write(ROOT / 'summary.json', dict(protocol=_hash(PLAN), source=_hash(H.ROOT/'summary.json'),
                                     mean_errors=mean_errors, matched=survival, rows=rows))


if __name__ == '__main__':
    globals()[sys.argv[1]]()
