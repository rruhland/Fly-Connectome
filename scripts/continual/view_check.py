"""File-only candidate visibility check before calibration. Never calls a motor."""
from argparse import ArgumentParser
import json
from pathlib import Path
import numpy as np


def detect(frames):
    from .async_views import sight
    x = np.asarray(frames)
    if x.shape!=(2,480,640,3) or x.dtype!=np.uint8:
        raise ValueError('Expected uint8 RGB, outside then wrist, shape (2,480,640,3)')
    return [sight(np.ascontiguousarray(frame)) is not None for frame in x]


def table(candidates,expected):
    a = np.asarray(candidates)
    if a.ndim!=2 or a.shape[1]!=2 or not len(a) or a.dtype!=bool:
        raise ValueError('Expected nonempty boolean detection pairs')
    errors = a!=expected
    return dict(count=len(a),outside_errors=int(errors[:,0].sum()),wrist_errors=int(errors[:,1].sum()),
                suspect_pairs=np.flatnonzero(errors.any(1)).tolist())


def screen(root):
    root = Path(root).resolve()
    result = {}
    for name in ('held','empty'):
        folder = root/name
        if folder.resolve()!=folder:
            raise ValueError('Expected a local folder')
        signals = []
        for path in sorted(folder.glob('*.npy')):
            if path.is_symlink() or path.resolve().parent!=folder:
                raise ValueError('Expected a local frame')
            signals.append(detect(np.load(path,allow_pickle=False)))
        result[name] = table(signals,name=='held')
    return dict(result,clean=not any(r['suspect_pairs'] for r in result.values()))


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('folder',type=Path)
    report = screen(cli.parse_args().folder)
    print(json.dumps(report))
    if not report['clean']:
        raise SystemExit(1)
