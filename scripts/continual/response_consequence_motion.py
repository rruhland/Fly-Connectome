"""CL1654 supplementary checks on common movement and impact margins."""
import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import motion_quality, response_consequence as audit
from .response_consequence import ROOT, SRC, MODES


def active(r):
    return {i for i, t in enumerate(r['trace']) if t['started'] and not t['stopped']}


def rapid(axis):
    valid = np.flatnonzero(abs(axis) > motion_quality.THRESHOLD)
    turns = valid[1:][np.diff(np.sign(axis[valid])) != 0]
    return int((np.diff(turns) <= 3).sum())


def movement(r, window):
    if not window:
        return None
    trace = r['trace'][min(window) - 1:max(window) + 1]
    assert len(trace) == len(window) + 1
    result = {}
    for k in ('issued', 'measured'):
        q = np.array([t[k] for t in trace])
        stats = motion_quality.score(np.arange(len(q)) / 30, q, motion_quality.AXES)['arm']
        result[k] = dict(turns=[rapid(a) for a in (np.diff(q, axis=0) * 30).T],
                         speed=stats['speed'], jerk=stats['jerk_per_speed'],
                         reversals=stats['reversals'], frames=len(window))
    return result


def summarize(rows):
    out = {}
    for mode in MODES:
        out[mode] = {}
        for key in ('issued', 'measured'):
            values = [(g, z[mode][key]) for g, z in rows if z[mode]]
            axes = np.array([x['turns'] for _, x in values])
            out[mode][key] = dict(
                axes=axes.sum(axis=0), total=axes.sum(),
                by_setup=[sum(sum(v['turns']) for g, v in values if g == k) for k in range(4)],
                speed=np.median([x['speed'] for _, x in values if x['speed'] is not None]),
                jerk=np.median([x['jerk'] for _, x in values if x['jerk'] is not None]),
                reversals=sum(x['reversals'] for _, x in values),
                frames=sum(x['frames'] for _, x in values))
    return out


def main(dest=ROOT / 'motion.json'):
    if dest.exists():
        raise FileExistsError(dest)
    paths = [Path(__file__), Path(motion_quality.__file__), Path(audit.__file__), ROOT / 'results.json.gz']
    scored = json.loads(gzip.decompress(paths[-1].read_bytes()))
    roster = {r['seed']: r for r in scored['rows']}
    panels = {k: [] for k in ('all_four', 'memory_three', 'full')}
    records = []
    for g in range(4):
        source = SRC / f'check-{g}.json'
        paths.append(source)
        check = json.loads(source.read_bytes())['rows']
        histories = []
        for m in (*MODES, 'base'):
            p = SRC / f'{m}-{g}.json.gz'
            paths.append(p)
            histories.append(json.loads(gzip.decompress(p.read_bytes())))
        for info, *items in zip(check, *histories, strict=True):
            seed = info['seed']
            assert all(r['seed'] == seed for r in items)
            windows = [active(r) for r in items]
            common = set.intersection(*windows)
            three = set.intersection(*windows[:3])
            assert len(common) == info['common']
            entry = dict(seed=seed, group=g)
            for name in panels:
                panel = {}
                for k, m in enumerate(MODES):
                    win = {'all_four': common, 'memory_three': three, 'full': windows[k]}[name]
                    values = movement(items[k], win)
                    assert info[m]['hits'] == roster[seed]['result'][m]['hits'][1]
                    if values and name != 'memory_three':
                        ref = info[m]['motion' if name == 'all_four' else 'full_motion']
                        for side in ('issued', 'measured'):
                            assert sum(values[side]['turns']) == ref[side]['fast']
                    panel[m] = values
                panels[name].append((g, panel))
                entry[name] = panel
            records.append(entry)
    stats = {k: summarize(v) for k, v in panels.items()}
    pins = {str(p.resolve().relative_to(Path.cwd())): sha256(p.read_bytes()).hexdigest() for p in paths}
    with dest.open('x') as f:
        json.dump(dict(stats=stats, rows=records, pins=pins, cpu=process_time()), f,
                  default=lambda x: x.tolist(), allow_nan=False)
        f.write('\n')
    for k, data in stats.items():
        for m, d in data.items():
            print(k, m, [(v['total'], v['by_setup'], v['axes'], round(v['speed'], 2),
                          round(v['jerk']), v['reversals'], v['frames']) for v in d.values()])


if __name__ == '__main__':
    main()
