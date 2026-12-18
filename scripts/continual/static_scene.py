"""CL581. Disconnected duplicate-content preflight on two-camera recordings."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import numpy as np


def stamps(root,rows):
    root = Path(root).resolve()
    for row in rows:
        path = (root/row['file']).resolve()
        if path.parent!=root or path.suffix!='.npy':
            raise ValueError('Expected local recording frames')
        pair = np.load(path,allow_pickle=False)
        if pair.shape!=(2,480,640,3) or pair.dtype!=np.uint8:
            raise ValueError('Expected two 640 by 480 RGB frames')
        yield tuple(sha256(frame.tobytes()).digest() for frame in pair)


def screen(pairs):
    previous = None
    repeated = [[],[]]
    n = 0
    for i,pair in enumerate(pairs):
        if len(pair)!=2:
            raise ValueError('Expected two image streams')
        n += 1
        if previous is not None:
            for j in (0,1):
                if pair[j]==previous[j]:
                    repeated[j].append(i)
        previous = pair
    if n<2:
        raise ValueError('At least two image pairs required')
    first = [min(r,default=None) for r in repeated]
    return dict(pairs=n,outside=len(repeated[0]),wrist=len(repeated[1]),
                first_pair=min((v for v in first if v is not None),default=None))


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('recording',type=Path)
    root = cli.parse_args().recording
    rows = json.loads((root/'frames.json').read_text())
    result = screen(stamps(root,rows))
    print(json.dumps(result))
    if result['first_pair'] is not None:
        raise SystemExit(1)
