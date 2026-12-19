"""Local file-only diagnostics for the stationary held-ball and empty checks."""
from argparse import ArgumentParser
import json
from pathlib import Path
import numpy as np
from . import async_views, view_check

EDGES = ('left','right','top','bottom')
NAMES = ('external','wrist')


def nearest(ball):
    if ball is None:
        return None
    x,y = ball.center
    distances = np.array([x,639-x,y,479-y])-ball.radius
    if not np.isfinite(distances).all() or ball.radius<=0:
        raise ValueError('Invalid candidate')
    index = int(np.argmin(distances))
    return dict(edge=EDGES[index],margin_px=round(float(distances[index]),2))


def screen(root):
    """Keep the CL585 pass condition and explain which view needs inspection."""
    root = Path(root).resolve()
    result = {}
    for name in ('held','empty'):
        folder = root/name
        if folder.resolve()!=folder:
            raise ValueError('Expected a local folder')
        views = {k:[] for k in NAMES}
        for path in sorted(folder.glob('*.npy')):
            if path.is_symlink() or path.resolve().parent!=folder:
                raise ValueError('Expected a local frame')
            frames = np.load(path,allow_pickle=False)
            if frames.shape!=(2,480,640,3) or frames.dtype!=np.uint8:
                raise ValueError('Expected two 640 by 480 RGB frames in external, wrist order')
            for key,frame in zip(NAMES,frames,strict=True):
                views[key].append(nearest(async_views.sight(np.ascontiguousarray(frame))))
        signals = [[v is not None for v in row] for row in zip(*views.values(),strict=True)]
        summary = view_check.table(signals,name=='held')
        for key,items in views.items():
            errors = [i for i,v in enumerate(items) if (v is not None)!=(name=='held')]
            found = [dict(index=i,**v) for i,v in enumerate(items) if v is not None]
            summary[key] = dict(suspect=errors,closest=min(found,key=lambda v:v['margin_px'],default=None))
        result[name] = summary
    return dict(result,clean=not any(r['suspect_pairs'] for r in result.values()))


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('folder',type=Path)
    report = screen(cli.parse_args().folder)
    print(json.dumps(report,allow_nan=False))
    if not report['clean']:
        raise SystemExit(1)
