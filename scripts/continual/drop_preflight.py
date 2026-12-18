"""Offline SO-101 camera preflight. No motor dispatch or live device access."""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
from time import perf_counter_ns
import numpy as np
from . import camera_replay as old,fast_white


def preflight(folder,deadline_ms=66.67,detect=fast_white.read,now=perf_counter_ns):
    """Replay captured timestamps, including processing backlog on a serial worker."""
    if not np.isfinite(deadline_ms) or deadline_ms<=0:
        raise ValueError('Expected a positive finite result deadline')
    root = Path(folder).resolve()
    rows = json.loads((root/'frames.json').read_text())
    if not rows:
        raise ValueError('Empty recording')
    previous = None
    end = 0
    reports = []
    initialized = False
    for i,row in enumerate(rows):
        rec = {'index':i}
        reports.append(rec)
        why = old.reject(row,previous)
        if why:
            rec['status'] = why
            continue
        previous = row
        capture = min(row['outside_ns'],row['wrist_ns'])
        start = max(end,row['ready_ns'])
        if start-capture>deadline_ms*1.e6:
            rec['status'] = 'backlog'
            continue
        path = (root/row['file']).resolve()
        if path.parent!=root or path.suffix!='.npy':
            raise ValueError('Expected local NPY pair')
        rgb = np.load(path,allow_pickle=False)
        if rgb.shape!=(2,480,640,3) or rgb.dtype!=np.uint8:
            raise ValueError('Expected two 640 by 480 uint8 RGB images')
        rig = [old.lens(row[k]) for k in ('outside','wrist')]
        if not initialized:
            detect(rig,rgb)
            initialized = True
        begin = now()
        p,method = detect(rig,rgb)
        elapsed = now()-begin
        end = start+elapsed
        rec.update(age_ms=(end-capture)*1.e-6,processing_ms=elapsed*1.e-6)
        if end-capture>deadline_ms*1.e6:
            rec['status'] = 'late'
        elif p is None or not np.isfinite(p).all():
            rec['status'] = 'missing'
        else:
            rec.update(status='available',view=method,position=p.tolist())
    return dict(deadline_ms=deadline_ms,counts=dict(Counter(r['status'] for r in reports)),frames=reports)


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('--deadline-ms',type=float,default=66.67)
    options = parser.parse_args()
    print(json.dumps(preflight(options.folder,options.deadline_ms),allow_nan=False))
