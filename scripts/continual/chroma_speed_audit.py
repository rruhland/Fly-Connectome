"""CL1582. Isolate the radius channel on archived trajectory reconstructions."""
import argparse
import json
from pathlib import Path
from statistics import mean, median

import numpy as np

from . import chroma_speed_score as score, sensor_residual as calibration
from .chroma_speed_score import ROOT, size


def audit():
    source = ROOT/'results.json.gz'
    files = [Path(__file__), ROOT/'RECONSTRUCTION.md', source,
             Path(score.__file__), Path(calibration.__file__), Path(calibration.source.__file__)]
    pins = {str(p.resolve().relative_to(Path.cwd())): score.run.digest(p) for p in files}
    weights = score.read(source)['weights']['raw']
    desk = size.desk(pins)
    marks = size.view.real(pins)
    groups = calibration.pairs()
    model = calibration.fit(groups[:4], False)
    panels = {}
    for mode in ('fast', 'rigid', 'short', 'moved'):
        path = calibration.source.ROOT/f'{mode}.json'
        pins[str(path)] = score.run.digest(path)
        panels[mode] = json.loads(path.read_bytes())['frames']
    outputs = []
    for i, d in enumerate(desk):
        m = marks[d['key']]
        e = d['evidence']
        variants = dict(recorded=e['size'])
        for mode, panel in panels.items():
            history = []
            for p, v in zip(m, panel[i], strict=True):
                assert abs(p.frame-v['frame']*1000) < 1.e-7
                assert abs(p.read-v['read']*1000) < 1.e-7
                history.append(v['ratio'])
            feat = size.evidence(m, history)
            if feat:
                variants[mode] = feat['size']
        corrected = [model.predict('local', x, v['ratio'], v['wrist'])[0]
                     for x, v, _, _ in groups[i]]
        feat = size.evidence(m, corrected)
        if feat:
            variants['corrected'] = feat['size']
        assert all(v[:-4] == e['position'] for v in variants.values())
        outputs.append(dict(key=d['key'], target=d['target'], sizes={k: v[-4:-1] for k, v in variants.items()},
                       errors={k: float(np.dot(weights, v))-d['target'] for k, v in variants.items()}))
    stats = {}
    for key in ('recorded', *panels, 'corrected'):
        valid = [r for r in outputs if key in r['sizes']]
        values = np.array([r['sizes'][key] for r in valid])
        if len(valid):
            stats[key] = dict(n=len(valid), median=np.median(values, axis=0).tolist(),
                below=(values < 1.).sum(axis=0).tolist(),
                mae=mean(abs(r['errors'][key]) for r in valid),
                later=mean(abs(r['errors'][key]) for r in valid if r['key'] >= 55))
    return dict(stats=stats, rows=outputs, pins=pins)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--record', action='store_true')
    args = p.parse_args()
    path = ROOT/'reconstruction.json'
    result = audit()
    if args.record:
        with path.open('x') as f:
            json.dump(result, f, allow_nan=False, indent=2)
            f.write('\n')
    else:
        assert result == json.loads(path.read_bytes())
    print('CPU', score.run.cpu(), result['stats'])


if __name__ == '__main__':
    main()
