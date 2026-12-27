"""CL1710. Distinguish whole camera groups from the six-film order controls."""
import gzip
import json
from pathlib import Path
from time import process_time

import numpy as np

from .delay_readout import ROOT,MODES,src


def compare(rows):
    assert len(rows)==96
    clusters = np.array([x['group'] for x in rows])
    # Order is camera group, initial speed assignment, chronological drop.
    slow = np.array([bool(i//6%2)^(r['offer'] in (2,3)) for i,r in enumerate(rows)])
    assert all(r['offer']==i%6 and r['group']==i//24 for i,r in enumerate(rows))
    correct = (np.array([r['signal'] for r in rows])>0)==slow
    scores = np.array([r['hits'] for r in rows])
    assert scores.shape==(96,len(MODES))
    def totals(mask):
        return dict(hits=scores[mask].sum(0).tolist(),firsts=(scores[mask]>=1).sum(0).tolist(),
                    pairs=(scores[mask]>=2).sum(0).tolist())
    gain = scores[:,1]-scores[:,0]
    return dict(identified=int(sum(correct)),gains=[dict(index=i,seed=r['seed'],correct=bool(correct[i]),
                delta=int(gain[i]),slow=bool(slow[i])) for i,r in enumerate(rows) if gain[i]],
                omit=[int(gain[clusters!=j].sum()) for j in range(4)],
                groups=[totals(clusters==j) for j in range(4)],slow=totals(slow),fast=totals(~slow))


def main():
    t = process_time()
    path = ROOT/'results.json.gz'
    data = json.loads(gzip.decompress(path.read_bytes()))
    audit = compare(data['data']['switch'])
    print(audit)
    with (ROOT/'groups.json').open('x') as f:
        json.dump(dict(audit=audit,pins=src.pins([path,Path(__file__)]),cpu=process_time()-t),f)
        f.write('\n')


if __name__=='__main__':
    main()
