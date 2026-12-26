"""CL1629. Descriptive exchange of the chosen action across matched optical histories."""
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from .early_credit_play import read, ROOT, NEW, job, src, ref


def swap(rows, arms, mode):
    by_offer = defaultdict(dict)
    for r in rows:
        if r['arm'] in arms:
            by_offer[r['panel'],r['seed']][r['arm']] = r
    assert len(by_offer)==48
    totals,changes = [],[]
    for distance in range(len(arms)):
        original,exchanged,changed = [],[],0
        for (_,seed),lookup in by_offer.items():
            for j,k in enumerate(arms):
                other = arms[(j+distance)%len(arms)]
                r = lookup[k]
                donor = lookup[other]
                a,b = [x['table'][mode]['inputs'] for x in (r,donor)]
                assert a is None and b is None or a[:5]==b[:5]
                own,sub = [int(np.argmax(x['probe']['choices'][mode])) for x in (r,donor)]
                if mode in ('vision','pooled'):
                    assert own==sub
                scores = r['probe']['scores']
                i,v = scores[own],scores[sub]
                changed += own!=sub
                original.append(i)
                exchanged.append(v)
                if i!=v:
                    changes.append(dict(arm=k,other=other,panel=r['panel'],seed=seed,
                                  own=own,assigned=sub,original=i,exchanged=v))
        d = np.subtract(original,exchanged)
        totals.append(dict(distance=distance,changed=changed,**job.totals(np.array(exchanged)),
                          gains_for_own=int(d.clip(min=0).sum()),
                          losses_for_own=int(-d.clip(max=0).sum())))
    return dict(totals=totals,changes=changes)


def main():
    archive = ROOT/'results.json.gz'
    data = read(archive)
    files = list(map(Path,data['pins']))
    assert src.pins(files)==data['pins']
    files.extend([archive,Path(__file__)])
    out = {}
    for split,arms in [('new',tuple(NEW)),('previous',job.SCREEN)]:
        out[split] = {m:swap(data['rows'],arms,m) for m in ('full','wrong','vision','pooled')}
        print(split,out[split]['full']['totals'])
    with (ROOT/'swap.json').open('x') as f:
        json.dump(dict(stats=out,cpu=ref.job.cpu(),pins=src.pins(files)),f,allow_nan=False)
        f.write('\n')


if __name__=='__main__':
    main()
