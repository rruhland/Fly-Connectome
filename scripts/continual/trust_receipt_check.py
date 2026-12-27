"""Read-only sensitivity for using closest vs earliest retained support."""
import gzip
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np
from . import trust_receipt_score as score
from .trust_receipt_score import motor,ROOT,REFERENCE,util


def main():
    files = [*score.inputs(),Path(__file__),ROOT/'CHECK.md',ROOT/'results.json.gz']
    data,keys = score.streams(files)
    original = json.loads(gzip.decompress((ROOT/'results.json.gz').read_bytes()))
    ref = json.loads(gzip.decompress(REFERENCE.read_bytes()))['panels']['counts']['rows']
    choice = motor.choice
    changed = 0
    def closest(x,bank,outcomes):
        nonlocal changed
        v = choice(x,bank,outcomes)
        if len(bank):
            nearest = np.log1p(np.sqrt(motor.distance(x,bank).min())*2.)
            changed += abs(nearest-v.probe[0])>1.e-10
            v.probe[0] = nearest
        return v
    with patch.object(motor,'choice',closest):
        rows = score.replay(data,ref)
    for a,b in zip(rows,original['rows'],strict=True):
        np.testing.assert_array_equal(a['y'],b['y'])
        np.testing.assert_array_equal(a['p'][:3],b['p'][:3])
    stats = score.summarize(rows)
    for k,v in stats.items():
        print(k,v['initial']['early']['learn'],v['late']['early']['learn'],flush=True)
    score.write(ROOT/'check.json.gz',dict(stats=stats,rows=rows,changed=int(changed),
                                          pins=util.pins(files)|keys,cpu=process_time()))


if __name__=='__main__':
    main()
