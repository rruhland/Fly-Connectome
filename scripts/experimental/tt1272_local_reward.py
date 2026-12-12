"""Can nearby outcomes protect a fragile stroke that a single shared pulse spoils?"""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import tt1271_pulse_replay as native
from .tt4_transfer_trial import _read, _write, _hash

P = native.P
ROOT = Path('artifacts/tt1272_local_reward')
PLAN = ROOT / 'protocol.json'
SCALE = np.array([.25, .65, .15, 1.15, .04])


def key(x):
    a, b, c, vx, vy, vz = x[:6]
    bounce = (vz + np.sqrt(max(0., vz**2 + 19.62*(c - .78)))) / 9.81
    time = (-1.35 - b) / vy
    return np.array([a + vx*time, -vy, -b - vy*bounce, vx, time - bounce]) / SCALE


def fit(examples, excluded):
    """Build readouts offline, with no use of the held point or its other returns."""
    train = [v for v in examples if v['launch'] != excluded]
    paid = np.array([r['paid'] for r in train], bool)
    y = np.array([r['awards'] for r in train], dtype=int)
    # Nominate only pulses that saved two or more other shots at unit dose.
    support = (y[~paid, :, 1].sum(0) >= 2)
    # Give double credit to a rescue that tolerates both neighboring amplitudes.
    score = y.sum(axis=2) + 3*y.min(axis=2)
    score[paid] = 0
    score[:, ~support] = 0
    return dict(x=np.array([v['key'] for v in train]), paid=paid, score=score,
                pulses=P.bank())


def readout(model, x):
    """A fixed table of learned motor preferences indexed by two public cues."""
    near = np.argsort(np.linalg.norm(model['x'] - key(x), axis=1), kind='stable')[:2]
    if model['paid'][near].any():
        return None
    strength = model['score'][near].sum(axis=0)
    if not strength.any():
        return None
    # A single population readout. Ties favor a widely shared then smaller motion.
    options = np.flatnonzero(strength == strength.max())
    idx = max(options, key=lambda j: (model['score'][:, j].sum(), -np.linalg.norm(model['pulses'][j])))
    return dict(index=int(idx), pulse=model['pulses'][idx].tolist())


def onset(r):
    p = _read(Path(r['origin']))['points'][r['point']]
    return p['windows'][r['leg']]['ticks'][0]['x']


def choices(rows):
    examples = [dict(v, key=key(onset(rows[v['i']]))) for v in native.lessons()]
    return {str(i): readout(fit(examples, r['launch']), onset(r))
            for i, r in enumerate(rows) if r['active']}


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    rows = P.check()
    files = [Path(__file__), Path(native.__file__), P.PLAN, P.SCORES,
             native.PLAN, native.ROOT / 'summary.json']
    pins = {str(p.resolve().relative_to(Path.cwd())): _hash(p) for p in files}
    _write(PLAN, dict(pins=pins, method='Exploratory response to TT1271, after '
        'inspection of historical outcomes and neighbor identities on both panels. '
        'Use TT1270 practice only. Exclude all responses on the same launch. '
        'Read projected crossing, speed, bounce depth, lateral speed and interval '
        'from projected bounce to crossing from the onset camera. Veto an edit '
        'if either nearest training approach won originally. Otherwise use their '
        'combined motor votes, three extra votes for winning at every amplitude. '
        'Require at least two practice saves at unit dose globally. '
        'Retry all changes live at both signs and zero with TT1271 native replay '
        'on TT1189 and TT1251 separately. No fresh development or online credit.',
        gate='Stop without both panels showing net two or more, no spoil and a '
             'higher total than sign reversal.', choices=choices(rows)))


def run():
    cfg = _read(PLAN)
    assert all(_hash(Path(k)) == v for k, v in cfg['pins'].items())
    rows = P.check()
    selected = choices(rows)
    assert selected == cfg['choices']
    with patch.multiple(native, ROOT=ROOT, PLAN=PLAN):
        outcomes = native.evaluate(rows, selected)
    reports = {str(p): native.summary([v for v in outcomes if rows[v['i']]['panel'] == p])
               for p in P.PANELS}
    _write(ROOT / 'summary.json', dict(protocol=_hash(PLAN), outcomes=outcomes, results=reports,
            advance=all(v['advance'] for v in reports.values())))
    print(reports)


if __name__ == '__main__':
    for action in sys.argv[1:]:
        globals()[action]()
