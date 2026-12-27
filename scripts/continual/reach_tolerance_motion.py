"""CL1920. Post-hoc movement and practical displacement checks."""
from pathlib import Path
import json

from . import reach_tolerance_score as score, rally_reuse_score as metrics
from .reach_tolerance_score import ROOT, read, pins, cpu

OUT = ROOT/'movement.json'


def summarize(data, files):
    groups = {mode: [] for mode in ('unchanged', 'timing', 'full', 'adaptive')}
    physical = {}
    for i in (2, 4, 8):
        path = ROOT/f'panel_{i}.json.gz'
        files.add(path)
        for r in read(path)['rows']:
            physical[i, r['alt'], r['mm']] = r['trials']
    held = [r for r in data['rows'] if r['reserved']]
    for row in held:
        trials = physical[row['i'], row['alt'], row['mm']]
        n = min(len(t['obs']) for t in trials.values())
        for mode in groups:
            trial = trials[row['selected'] if mode == 'adaptive' else mode]
            groups[mode].append(dict(obs=trial['obs'][:n], actions=trial['actions'][:n-1]))
    moves = {mode: metrics.motion([dict(points=points)]) for mode, points in groups.items()}
    changes = {str(mm): score.tally([r for r in held if r['shift_mm'] > mm]) for mm in (1, 10, 25)}
    return dict(motion=moves, over_mm=changes)


def main():
    files = {Path(__file__), Path(metrics.__file__), score.OUT}
    out = summarize(json.loads(score.OUT.read_text()), files)
    out.update(pins=pins(files), cpu=cpu())
    with OUT.open('x') as f:
        json.dump(out, f, indent=2)
        f.write('\n')
    for mode, result in out['motion'].items():
        print(mode, [round(result['measured'][k], 3) for k in ('rms', 'rapid_rate', 'jerk')],
              round(result['issued']['jerk']))


if __name__ == '__main__':
    main()
