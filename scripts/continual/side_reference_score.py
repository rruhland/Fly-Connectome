"""CL1598. Check the independent projection and the two size interventions."""
import argparse
from math import isclose
from pathlib import Path
from statistics import median

from . import side_reference as study, size_play_score as old
from .side_reference import PANEL, ROOT, run

CONTRASTS = dict(original=('standard', 'raw'), exchange=('new', 'raw_new'),
                 calibrated=('standard', 'new'), uncorrected=('raw', 'raw_new'))


def packet_check(row, apply):
    """Reconstruct held scale and independently project only original packets."""
    from .flexible_desk import Vision
    observer = Vision()
    candidates, fixed, at, lock_at = [], None, None, None
    slots = iter(row['detections'])
    count = 0
    scale = 1.
    for tick in row['trace']:
        clock = tick['obs']['now']
        for sent in tick['obs']['samples']:
            d = next(slots)
            gate, hand, b, f = d['gate'], d['wrist'], d['ball'], d['face']
            assert gate['read'] == clock and gate['stamp'] <= clock
            wrist = hand['ball'] if hand and clock-hand['stamp'] <= .068 else None
            if observer.lock is None and fixed is None:
                if b and f and abs(b[0]-f[0]) < .75*f[2]:
                    candidates.append((gate['stamp'], b))
                    if len(candidates) >= 5:
                        window = candidates[-5:]
                        radius = median(p[1][2] for p in window)
                        extent = max(abs(p[1][k]-q[1][k]) for k in range(2)
                                     for p in window for q in window)
                        if radius >= 10 and extent < .18*radius and window[-1][0]-window[0][0] <= .20:
                            fixed, at = radius, clock
                else:
                    candidates.clear()
            packet = observer.observe(dict(stamp=gate['stamp'], ball=b, face=f), wrist)
            if observer.lock is not None and lock_at is None:
                lock_at = clock
                if fixed and apply:
                    scale = float(observer.lock[2])/fixed
            assert (sent is None) == (packet is None)
            if packet:
                assert sent['t'] == gate['stamp']+.5
                for key in ('y','z','vz'):
                    assert isclose(sent[key], packet[key]*scale, abs_tol=1.e-12, rel_tol=0.)
                count += 1
    assert next(slots, None) is None
    return dict(seed=row['seed'], projected=apply, n=count, scale=scale, candidate=fixed,
                old=float(observer.lock[2]) if observer.lock is not None else None,
                at=at, lock=lock_at)


def matched(left, right, g, size_change):
    common = True
    out = []
    for a, b in zip(left, right, strict=True):
        common &= a['prefix'] == b['prefix']
        q = old.effect(a, b, common)
        seen = 0
        if common:
            cutoff = q['first'].get('issued', float('inf'))
            for x, y in zip(a['detections'], b['detections']):
                if x['gate']['read'] > cutoff+1.e-7:
                    break
                assert x['gate']['stamp'] == y['gate']['stamp']
                assert x['gate']['read'] == y['gate']['read']
                assert x['wrist'] == y['wrist'] and x['face'] == y['face']
                assert bool(x['ball']) == bool(y['ball'])
                if x['ball']:
                    assert x['ball'][:2] == y['ball'][:2]
                if not size_change:
                    assert x == y
                seen += 1
            if 'issued' not in q['first']:
                assert seen == len(a['detections']) == len(b['detections'])
        out.append(old.compare(a, b, q, g, shared_frames=seen))
        common &= 'issued' not in q['first']
    return out


def report():
    from . import flexible_desk
    paths = old.files()+[Path(study.__file__), Path(old.__file__), Path(__file__), ROOT/'PROTOCOL.md',
                         old.ROOT/'results.json.gz', Path(flexible_desk.__file__)]
    pins = {str(p.resolve().relative_to(Path.cwd())): run.archive.digest(p) for p in paths}
    baseline = run.read(old.ROOT/'results.json.gz')
    checks, packets = [], []
    rows = {k: [] for k in CONTRASTS}
    for g in range(4):
        panel = dict(standard=run.read(run.baseline(PANEL, g)), raw=old.verified(old.ROOT, PANEL, g, pins),
                     new=old.verified(ROOT/'corrected', PANEL, g, pins),
                     raw_new=old.verified(ROOT/'raw', PANEL, g, pins))
        for p in (run.baseline(PANEL, g), run.altered(old.ROOT, PANEL, g)):
            assert pins[str(p)] == baseline['pins'][str(p)]
        checks.append({k: old.arm_check(panel[k], PANEL, g) for k in ('new','raw_new')})
        packets.append({k: [packet_check(r, k in ('new','raw_new')) for r in seq]
                        for k, seq in panel.items()})
        for label, (a,b) in CONTRASTS.items():
            rows[label].extend(matched(panel[a], panel[b], g, label in ('original','exchange')))
    stats = {k: old.summary(batch) for k, batch in rows.items()}
    for k, s in stats.items():
        s['horizons'] = [r['seed'] for r in rows[k] if r['causal']['changes']['horizon']]
    assert stats['original']['commands'] == baseline['stats'][PANEL]['commands']
    return dict(stats=stats, pins=pins, checks=checks, packets=packets, rows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--record', action='store_true')
    args = parser.parse_args()
    old.finish(ROOT, report(), args.record)


if __name__ == '__main__':
    main()
