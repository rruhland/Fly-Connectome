"""Offline CL739 audit. No simulation or policy updates.

The speed ceiling belongs to the archived linear readout. The 32 ms delay
belongs to the nominal simulated pitch plant. CL729's separate perturbation
can start with a shoulder reversal. Neither is a measured hardware bound.
"""
from collections import Counter
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT / 'artifacts/cl739_joint_moments'
STEP = 360 / 4096
HZ = 30
ONSET = (7 + 25) * HZ / 1000  # lag_probe.cjs, in exchanges
# body(ready).tangent[2].slice(1, 4) in joint_moments.cjs, m/rad.
LEVER = (-.28278389007208027, -.3095656969720473, -.23798157669174813)


def speed_ceiling(readout):
    """Maximize linear lift over independent ±8-count increments.

    Relax pitch and absolute position. This can overstate attainable speed
    even within the learner's model. Keep its own pending velocity unchanged.
    """
    h = readout['h']
    gain = 0.
    for weights, lever in zip(readout['weights'], LEVER, strict=True):
        def tap(j):
            return weights[j] if 0 <= j < len(weights) else 0.
        for k in range(math.ceil(h)):
            t = h - k - .5
            i = math.floor(t)
            f = t - i
            # Velocity coefficients live at interval centers in effects().
            gain += abs(((1-f)*tap(i) + f*tap(i+1)) * HZ * math.radians(lever))
    return readout['pending'][1] + 8*STEP*gain


def reads(row):
    previous = delta = (0, 0, 0)
    onset = None
    for t in row['trace']:
        target = tuple(round(x / STEP) for x in t['issued'][1:4])
        change = tuple(x-y for x, y in zip(target, previous))
        ask = t.get('readout')
        if ask:
            # JS Math.round breaks ties toward positive infinity.
            raw = tuple(math.floor(x / STEP + .5) for x in ask['change'])
            expected = tuple(max(-34, min(34, p + max(-8, min(8, x))))
                             for p, x in zip(previous, raw))
            assert target == expected
            # Evaluator only. Impact times are release-relative, like t.i.
            lead = next((hit['time']*HZ - t['i'] for hit in row['contacts']
                         if hit['time']*HZ > t['i'] + 1.e-9), math.inf)
            yield ask['h'], lead, dict(
                reads=1, above_ceiling=int(ask['speed'] > speed_ceiling(ask)),
                clipped=int(raw != change), eight_count=int(max(map(abs, change)) == 8),
                reversed=int(any(a*b < 0 and min(abs(a), abs(b)) >= 2
                                 for a, b in zip(change, delta))),
                new_disturbance=int(t['onset'] is not None and onset is None))
        previous, delta, onset = target, change, t['onset']


def audit():
    hashes = json.loads((ARCHIVE / 'results.json').read_text())['hashes']
    groups = {}
    for name, digest in hashes.items():
        data = (ROOT / name).read_bytes()
        if sha256(data).hexdigest() != digest:
            raise ValueError(f'Changed trace archive {name}')
        for row in json.loads(gzip.decompress(data)):
            if row['role'] == 'early':
                continue  # no conditional readout
            stats = groups.setdefault(row['role'], {k: Counter() for k in
                                      ('all', 'forecast_before_onset', 'impact_before_onset')})
            for h, lead, event in reads(row):
                stats['all'].update(event)
                if h < ONSET:
                    stats['forecast_before_onset'].update(event)
                if lead < ONSET - 1.e-9:
                    stats['impact_before_onset'].update(event)
    return dict(nominal_pitch_onset_ms=32, unit='reads with a conditional pitch request',
                groups=groups, hashes=hashes)


if __name__ == '__main__':
    result = audit()
    (ARCHIVE / 'authority.json').write_text(json.dumps(result, indent=2) + '\n')
