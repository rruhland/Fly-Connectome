"""CL738. Describe pitch targets, response and reversal on public, completed exchanges."""
import csv
from dataclasses import dataclass
import gzip
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from time import process_time

import numpy as np

from .motion_quality import DESK, reversals

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'artifacts/cl738_real_envelope/results.json'
ARCHIVE = ROOT / 'artifacts/cl736_first_repeat'
GAIN = ROOT / 'artifacts/cl696_desk_response/results.json'
AXES = ('shoulder', 'elbow', 'wrist')
STEP = 360 / 4096
PUBLIC = DESK + 'readings.csv'


@dataclass
class Trace:
    ms: np.ndarray
    target: np.ndarray
    encoder: np.ndarray


def counts(angle):
    return np.floor(angle / STEP + .5).astype(int)


def public_rows():
    data = subprocess.check_output(['git', 'show', PUBLIC], cwd=ROOT, text=True)
    rows = list(csv.DictReader(data.splitlines()))
    attempts, delays = {}, []
    for number in range(51, 59):
        group = [r for r in rows if int(r['id']) == number]
        def column(name):
            return np.array([float(r[name]) for r in group])
        def angles(prefix):
            return np.column_stack([column(f'{prefix}_{a}_deg') for a in AXES])
        t, u, q = column('read_ms'), angles('cmd'), angles('enc')
        wrote = column('wrote').astype(bool)
        elapsed = sum(column(k + '_ms') for k in ('sense', 'choose', 'convert', 'ack'))
        assert t[0] == 0 and np.all(np.diff(t) > elapsed[:-1])
        assert np.all(np.diff(u, axis=0, prepend=np.zeros((1, 3)))[~wrote] == 0)
        delays.extend(elapsed[wrote])
        attempts[number] = Trace(t, u, q), int(np.flatnonzero(wrote)[-1])
    return attempts, delays


def response(target, gain, swap=False):
    """CL736 nominal pitch angles before each write, with no CL729 disturbance.

    Normalize each CL696 step response to unit final gain as in lag_probe.cjs.
    A command becomes effective after 7 + 25 ms. The first read is at rest.
    """
    g = gain / gain[:, -1:]
    if swap:
        g = g[[1, 0, 2]]
    age = np.arange(len(target)) - (7 + 25) * .03
    du = np.diff(target, axis=0, prepend=np.zeros((1, 3)))
    out = np.zeros_like(target, dtype=float)
    for j, row in enumerate(g):
        h = np.interp(age, np.arange(len(row) + 1), np.r_[0., row])
        out[:, j] = np.convolve(du[:, j], h)[:len(target)]
    return out


def onset(ms, u, q):
    """Desk 65 signed travel at the first of two qualifying reads, one axis."""
    starts = np.flatnonzero(abs(u) >= .25)
    if not len(starts):
        return None
    i = starts[0]
    sign = np.sign(u[i])
    for k in range(i + 1, len(ms) - 1):
        if max(np.diff(ms[k - 1:k + 2])) > 55 or min(sign * u[k - 1:k + 1]) <= 0:
            break
        if min(sign * (q[k:k + 2] - q[i])) >= .25:
            return ms[k] - ms[i]
    return None


def unwind(u, q):
    """Net encoder displacement two reads after a first material target unwind."""
    low = np.minimum.accumulate(u)
    hits = np.flatnonzero((low <= -.25) & (u - low >= .25))
    if len(hits) and hits[0] + 2 < len(q):
        i = hits[0]
        return q[i + 2] - q[i]
    return None


def timing(traces):
    def summarize(values):
        valid = [v for v in values if v is not None]
        return dict(n=len(valid), median=float(np.median(valid)) if valid else None)
    out = {}
    for j, name in enumerate(AXES):
        delays = [onset(r.ms, r.target[:, j], r.encoder[:, j]) for r in traces]
        net = [unwind(r.target[:, j], r.encoder[:, j]) for r in traces]
        out[name] = dict(onset_ms=summarize(delays), unwind_deg=summarize(net),
                         continued_negative=sum(1 for v in net if v is not None and v < 0))
    return out


def envelope(traces):
    """Separate the first jump from read-to-read changes, never crossing attempts."""
    def span(x):
        return dict(low=x.min(axis=0).tolist(), high=x.max(axis=0).tolist())
    dt = np.concatenate([np.diff(r.ms) for r in traces])
    u = np.concatenate([r.target for r in traces])
    q = np.concatenate([r.encoder for r in traces])
    du = np.concatenate([np.diff(counts(r.target), axis=0) for r in traces])
    dq = np.concatenate([np.diff(r.encoder, axis=0) for r in traces])
    first = np.array([r.target[0] for r in traces])
    lo, hi = du.min(axis=1), du.max(axis=1)
    return dict(traces=len(traces), reads=len(u), subsequent_intervals=len(dt),
                read_gap_ms_p50_p95=np.percentile(dt, [50, 95]).tolist(),
                first_deg=span(first), first_counts=span(counts(first)),
                targets_deg=span(u), targets_counts=span(counts(u)), encoder_deg=span(q),
                later_step_counts=span(du), later_target_deg_s=span(du * STEP * 1000 / dt[:, None]),
                sampled_encoder_deg_s=span(dq * 1000 / dt[:, None]),
                any_negative_over_four=int(sum(lo < -4)), any_negative_eight=int(sum(lo == -8)),
                any_eight=int(sum(abs(du).max(axis=1) == 8)),
                mixed_sign=int(sum((lo < 0) & (hi > 0))))


def hold(trace, start):
    """Shoulder from the read selecting the last write, following CL728."""
    assert np.all(trace.target[start:] == 0)
    t = trace.ms[start:] - trace.ms[start]
    d = np.diff(trace.encoder[start:, 0])
    return dict(duration_ms=t[-1], path_deg=abs(d).sum(),
                late_deg=abs(d[t[:-1] >= 100]).sum(), reversals=reversals(1000 * d / np.diff(t)))


def simulations(gain):
    hashes = json.loads((ARCHIVE / 'results.json').read_text())['hashes']
    roles = {role: [] for role in ('lead', 'early', 'locked')}
    checked = 0
    for i in range(4):
        file = ARCHIVE / f'part-{i}.json.gz'
        data = file.read_bytes()
        assert sha256(data).hexdigest() == hashes[str(file.relative_to(ROOT))]
        for row in json.loads(gzip.decompress(data)):
            def pitch(key):
                return np.array([r[key][1:4] for r in row['trace']])
            u, q = pitch('issued'), pitch('measured')
            if not row['sign']:
                np.testing.assert_allclose(response(u, gain, row['swap']), q, rtol=0, atol=1e-11)
                checked += 1
            i0 = np.flatnonzero(np.any(u != 0, axis=1))[0]
            ms = np.arange(len(u) - i0) * 1000 / 30
            roles[row['role']].append(Trace(ms, u[i0:], counts(q[i0:]) * STEP))
    assert checked == 48 and all(len(v) == 48 for v in roles.values())
    return dict(checked_unperturbed=checked, hashes=hashes,
                roles={k: dict(envelope=envelope(v), timing=timing(v)) for k, v in roles.items()})


def analyze():
    attempts, delays = public_rows()
    gain = np.array(json.loads(GAIN.read_text())['gain'])
    real = [r for r, _ in attempts.values()]
    replay = {}
    for number, (r, _) in attempts.items():
        # Replay actual issued targets even where they exceed the simulator's write limit.
        predicted = response(counts(r.target) * STEP, gain)
        replay[number] = Trace(r.ms, r.target, counts(predicted) * STEP)
    tail, start = attempts[56]
    return dict(axes=AXES, step_deg=STEP, public=PUBLIC, gain_sha256=sha256(GAIN.read_bytes()).hexdigest(),
                r8=dict(envelope=envelope(real), writes=len(delays),
                        read_to_ack_ms_p50_p95=np.percentile(delays, [50, 95]).tolist(),
                        timing=timing(real), hold56=hold(tail, start)),
                replay=dict(timing=timing(replay.values()), hold56=hold(replay[56], start)),
                cl736=simulations(gain))


if __name__ == '__main__':
    start = process_time()
    OUT.write_text(json.dumps(analyze(), indent=2, allow_nan=False) + '\n')
    print('Analysis CPU seconds', round(process_time() - start, 4))
