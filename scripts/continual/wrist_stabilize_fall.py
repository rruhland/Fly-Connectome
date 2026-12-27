"""CL1810. Scale required apparent speed by observed distance from rest."""
from math import sqrt
from pathlib import Path

import numpy as np

from . import wrist_stabilize_rest as rest, wrist_stabilize_lower as lower
from .wrist_stabilize_rest import ROOT, score, replay, transfer, old

MODES = ('tilt', 'rest', 'fall', 'fall_rest', 'no_speed', 'no_speed_rest')


def acceleration(history, sample):
    origins = [x.mark for x in history[:6] if x.mark]
    _, y, r = np.median(origins, axis=0)
    start = [x for x in history if x.mark][-2]
    before, now = [(s.mark[1]-y)/r for s in (start, sample)]
    if before < 0 or now <= before:
        return
    return .040*((sqrt(now)-sqrt(before))/(sample.stamp-start.stamp))**2


def assess(history, sample, read):
    comparison = rest.assess(history, sample, read)
    if comparison is None:
        return
    g = acceleration(history, sample)
    keep = [k for k in ('tilt', 'rest') if k in comparison['accepted']]
    for base, suffix in [('tilt', ''), ('rest', '_rest')]:
        if ((sample.extent or 0.) >= comparison['floor'][base] and
                comparison['error'][base] <= score.observer.TOLERANCE):
            keep.append('no_speed'+suffix)
            if g is not None and g >= .5*9.81:
                keep.append('fall'+suffix)
    return dict(accepted=keep, g=g)


def controls(files):
    rows, seconds = [], 0.
    for i in range(8):
        src = ROOT/f'lower-{i}.json.gz'
        side = transfer.source.scene.ROOT/f'panel-{i}.json.gz'
        files.extend((src, side))
        data = score.checked(src)
        seconds += data['cpu']
        lookup = {r['fall']['seed']:r for r in score.checked(side)['rows']}
        for sample in data['rows']:
            for angle in transfer.ANGLES:
                panel = lookup[sample['seed']]
                assert panel['fall']['held']
                packets = score.transfer_packets(sample['series'], panel, angle)
                for j, checks in enumerate(list(rest.watch(packets, assess))[-2:]):
                    rows.append(dict(checks=checks, seed=sample['seed'], angle=angle,
                                     kind=sample['kind'], j=j))
    return rows, seconds


def summarize(primary, secondary, lowered):
    out = {}
    for mode in MODES:
        original = {}
        for age in old.AGES:
            original[age] = {}
            for angle in (0, *score.turns.TURNS):
                group = [r for r in primary if r['age']==age and r['angle']==angle]
                original[age][str(angle)] = score.main_summary(group, mode)
        desk, supported = {}, {}
        for angle in transfer.ANGLES:
            desk[str(angle)] = score.other_summary([r for r in secondary if r['angle']==angle], mode)
            supported[str(angle)] = {}
            for kind in lower.KINDS:
                group = [r for r in lowered if r['angle']==angle and r['kind']==kind]
                assert len(group)==48
                supported[str(angle)][kind] = score.count(group, mode, ['genuine'])
        out[mode] = dict(primary=original, desk=desk, controls=supported)
    return out


def compute():
    protocol = ROOT/'FALL.md'
    assert replay.digest(protocol) == lower.LOCK
    files = [Path(__file__), Path(lower.__file__), protocol, Path(rest.__file__),
             Path(score.__file__), Path(score.observer.__file__), ROOT/'rest.json.gz', ROOT/'results.json.gz']
    primary, secondary = rest.cases(score.checked(ROOT/'results.json.gz'), files, judge=assess)
    lowered, cpu = controls(files)
    summary = summarize(primary, secondary, lowered)
    earlier = score.checked(ROOT/'rest.json.gz')['stats']
    for name in ('tilt', 'rest'):
        assert all(d[name] == summary[name]['primary'][age][angle] for age, v in earlier['primary'].items()
                   for angle, d in v.items())
    return dict(primary=primary, desk=secondary, lowered=lowered, stats=summary, pins=replay.pin(files)), cpu


if __name__ == '__main__':
    start = replay.cpu()
    path = ROOT/'fall.json.gz'
    data, seconds = compute()
    data['cpu'] = replay.load(path)['cpu'] if path.exists() else seconds+replay.cpu()-start
    replay.archive(path, data)
    for mode, results in data['stats'].items():
        print(mode, [r['first'] for r in results['desk'].values()],
              [sum(row.values()) for row in results['controls'].values()])
    print('CPU seconds', round(data['cpu'], 2))
