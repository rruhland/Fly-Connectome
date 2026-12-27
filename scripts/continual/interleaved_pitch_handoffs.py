"""CL1707 diagnostic. Compare the same observer immediately before and after task changes."""
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import interleaved_pitch as model, interleaved_pitch_score as score
from .interleaved_pitch import ROOT

PLAN = ROOT/'HANDOFFS.md'
LOCK = 'a14bb5f05714aa94324ac7a7e9941a5d9c2a0daa31de25b2680b7de0f55b8a91'
OUT = ROOT/'handoffs.json'


def compare(before,after,receipts):
    estimates = np.stack((before,after))
    errors = np.array([score.probe(estimates,du,q) for du,q in receipts])
    return dict(n=len(receipts),mae=errors.mean(0).tolist(),
                worse=int(np.sum(errors[:,1]>errors[:,0])),errors=errors.tolist())


def amount(receipts):
    return dict(n=sum(len(u) for u,q in receipts),
                squared_degrees=float(sum(np.sum(u*u) for u,q in receipts)))


def analyze(data,old):
    def table(i,j):
        r = data['rows'][i]
        orig = old[i]
        return model.receipts(r['lead'],np.array(orig['f']),np.array(orig['ref']),
                              np.array(data['limits']),np.array(r['rates'][j]),np.array(r['q'][j]))
    stored = model.initial()
    records = []
    practice = [[(du,q) for _,du,q in model.practice(path)] for path in model.SOURCE]
    for group in range(4):
        idx = [i for i,r in enumerate(data['rows']) if r['group']==group]
        full = [table(i,0) for i in idx]
        own = [table(i,score.BOTH) for i in idx]
        pre = stored
        for du,q in practice[group]:
            stored = model.update(stored,du,q)
        middle = stored
        projected = compare(pre,middle,full)
        for i,(du,q) in zip(idx,own,strict=True):
            row = data['rows'][i]
            np.testing.assert_array_equal(row['incoming'][score.BOTH],model.body(stored))
            stored = model.update(stored,du,q)
            np.testing.assert_array_equal(row['after'][score.BOTH],model.body(stored))
        following = compare(middle,stored,practice[group+1]) if group<3 else None
        records.append(dict(group=group,bounce=amount(practice[group]),table=amount(own),
                            test_table=projected,test_next_bounce=following))
    return records


def main():
    assert score.digest(PLAN)==LOCK
    paths = (PLAN,score.OLD,score.TRIALS,*model.SOURCE,model.PRIOR,
             Path(__file__),Path(model.__file__),Path(score.__file__))
    pins = {str(p.resolve().relative_to(Path.cwd())):score.digest(p) for p in paths}
    records = analyze(score.read(score.TRIALS),score.read(score.OLD)['rows'])
    with OUT.open('x') as f:
        json.dump(dict(pins=pins,records=records,cpu=process_time()),f,allow_nan=False,separators=(',',':'))
    for r in records:
        print(r['group'],r['bounce'],r['table'])
        for k in ('test_table','test_next_bounce'):
            if r[k]:
                print(k,r[k]['mae'],r[k]['worse'],r[k]['n'])


if __name__=='__main__':
    main()
