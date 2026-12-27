"""CL1779. Score given verified receipts. Requires only the standard library."""
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, median
from time import process_time

ROOT = Path('artifacts/cl1779_wrist_recall')
MODES = ('prior', 'pool', 'recall', 'delete')
CONTROLS = ('prior', 'pool', 'delete')
METRICS = ('hits', 'rises', 'high')


def compare(rows, old, key):
    changes = {r['seed']: r['recall'][key]-r[old][key] for r in rows}
    groups = [sum(changes[r['seed']] for r in rows if r['group'] == g) for g in range(3)]
    return dict(net=sum(groups), groups=groups, without_best=sum(groups)-max(groups),
                gains=[s for s, n in changes.items() if n > 0],
                losses=[s for s, n in changes.items() if n < 0],
                lost_first=[r['seed'] for r in rows if r[old][key] and not r['recall'][key]])


def summarize(rows):
    def summary(mode):
        d = [r[mode] for r in rows]
        first = [c[0] for r in d if (c := r['calibration']['actual'])]
        return dict(tilt=mean(abs(r['calibration']['rest']) for r in d),
                    departure_n=len(first), departure_mm_s=1000*mean(map(abs, first)) if first else None,
                    unstarted=[r['seed'] for r in rows if not r[mode]['active']],
                    **{k: dict(total=sum(r[k] for r in d), median=median(r[k] for r in d),
                               depth=[sum(r[k] >= n for r in d) for n in (1, 2, 3, 4, 8)])
                       for k in METRICS})
    return dict(n=len(rows), modes={k: summary(k) for k in MODES},
                recall_vs={k: {m: compare(rows, k, m) for m in METRICS} for k in CONTROLS})


def decision(sections, holds):
    calibration = sections['first_return']['modes']
    tilt = all(calibration['recall']['tilt'] < calibration[k]['tilt'] for k in ('pool', 'delete'))
    def won(c):
        return (all(c[k]['net'] > 0 and not c[k]['lost_first'] and c[k]['without_best'] > 0
                    for k in ('hits', 'rises')) and c['high']['net'] >= 0)
    play = all(won(c) for phase in ('all', 'return') for c in sections[phase]['recall_vs'].values())
    return dict(calibration=tilt, play=tilt and play and not any(holds.values()))


def motion(rows):
    def eligible(d):
        return d and all(d[k]['jerk_per_speed'] is not None for k in ('measured', 'issued'))

    matched = [r for r in rows if all(eligible(r[k]['motion']) for k in MODES)]

    def per_actor(k):
        stops = [r[k]['end'] for r in rows if r[k]['end']]
        metrics = {}
        for axis in ('issued', 'measured'):
            paired = [r[k]['motion'][axis] for r in matched]
            metrics[axis] = dict(speed=median(x['speed'] for x in paired),
                                 jerk_per_speed=median(x['jerk_per_speed'] for x in paired),
                                 rapid=sum(x['fast'] for x in paired),
                                 rapid_full=sum(r[k]['full_motion'][axis]['fast']
                                                for r in rows if r[k]['full_motion']))
        return dict(axes=metrics, stops=len(stops), extended=sum(s['extended'] > 0 for s in stops),
                    peak_travel=max(s['travel'] for s in stops))

    return dict(matched=len(matched), modes={k: per_actor(k) for k in MODES})


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def compute(blocks):
    rows = [r for b in blocks for r in b['rows']]
    assert len(rows) == len({r['seed'] for r in rows}) == 21
    assert all(p['reissued'] == 7*75 for b in blocks for p in b['proof'].values())
    offers = [r for r in rows if r['level'] is not None]
    assert len(offers) == 18
    held = {k: sum(r[k]['active'] for r in rows if r['level'] is None) for k in MODES}
    phases = dict(all=range(6), first=[0], second=[1], later=range(1, 6), changed=[2, 3],
                  first_change=[2], first_return=[4], second_return=[5])
    phases['return'] = [4, 5]
    sections = {name: summarize([r for r in offers if r['offer'] in indices])
                for name, indices in phases.items()}
    for level in (.62, .78):
        sections[str(level)] = summarize([r for r in offers if r['level'] == level])
    return dict(sections=sections, held=held, motion=motion(offers),
                decision=decision(sections, held))


def main():
    paths = [ROOT/f'check-{g}.json' for g in range(3)]
    blocks = [json.loads(p.read_bytes()) for p in paths]
    for b in blocks:
        assert all(digest(Path(k)) == v for k, v in b['pins'].items())
    report = compute(blocks)
    extra = ('wrist_recall_score', 'wrist_recall_verify', 'remount_response_score')
    paths.extend(Path('scripts/continual')/f'{x}.py' for x in extra)
    report.update(cpu=sum(d['cpu'] for d in blocks)+process_time(),
                  pins={str(f): digest(f) for f in paths})
    with (ROOT/'results.json').open('x') as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write('\n')
    print(report['decision'], report['cpu'])


if __name__ == '__main__':
    main()
