"""After native scoring, quantify the observer's +10 estimate on matched responses."""
from pathlib import Path

import numpy as np

from . import tt1103_native_preparation as N
from .tt4_transfer_trial import _hash, _read, _write

OUT = N.ROOT/'observer.json'


def assess(rows):
    result = []
    for i,row in enumerate(rows):
        file = N.path(i)
        assert _hash(file)==row['file_hash']
        z = _read(file)
        old = _read(Path(row['file']))['points'][row['j']]['windows'][row['k']]['ticks']
        new = z['history']
        if not z['active'] or min(len(old),len(new))<11:
            continue
        def body(w):
            return N.P.Body.body(w[10]['q'],w[9]['q'],w[10]['ref'])
        def norm(r):
            return np.linalg.norm(r.reshape(3,5),axis=1).tolist()
        residual = body(old)-body(new)
        dx = None
        if old[10]['x'] is not None and new[10]['x'] is not None:
            dx = float(np.max(abs(np.subtract(old[10]['x'],new[10]['x']))))
        result.append(dict(i=i,label=row['label'],raw=norm(residual),
                           estimated=norm(residual-z['delta']),camera_difference=dx))
    return result


def aggregate(rows):
    report = {}
    for key in ('practice','transfer'):
        group = [r for r in rows if (r['label']=='TT969')==(key=='practice')]
        if not group:
            continue
        raw = np.array([r['raw'] for r in group])
        delta = np.array([r['estimated'] for r in group])
        report[key] = dict(n=len(group),raw_median=np.median(raw,0).tolist(),
                           corrected_median=np.median(delta,0).tolist(),
                           improved=(delta<raw).sum(0).tolist())
    return report


if __name__=='__main__':
    f = N.ROOT/'summary.json'
    rows = assess(_read(f)['rows'])
    report = aggregate(rows)
    _write(OUT,dict(script=_hash(Path(__file__)),source=_hash(f),rows=rows,report=report))
    print(report)
