"""Attribute actual changed decisions to earlier wins, losses and individual shots."""
from pathlib import Path
from itertools import combinations
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2045_lift_audit as J
from .tt4_transfer_trial import _read,_write

ROOT = Path('artifacts/tt2047_carry_effects')


def report():
    src = J.ROOT/'summary.json'
    s = _read(src)
    check = J.Check()
    visits = s['summary']['online']['visits']
    rows = []
    matched = {(v['i'],v['j'],v['k']):v for v in s['changes']['frozen']}
    for i,v in enumerate(visits):
        f = J.R.ROOT/'online'/f"fixed-{v['i']:02}.json.gz"
        c = _read(f)['points'][v['j']]['credit'][v['k']]
        q = np.array(c['eligibility']['estimate'])
        action = check.choose(q)[0]
        assert action==v['action'] and v['frozen']==check.choose(q,[])[0]
        if action!=v['frozen']:
            changes = matched.get((v['i'],v['j'],v['k']))
            if changes:
                assert changes['actions']==[action,v['frozen']]
            def ablate(omit):
                return check.choose(q,[r for n,r in enumerate(check.records) if n not in omit])[0]
            singles = [[k] for k in range(i) if ablate([k])==v['frozen']]
            pairs = [] if singles else [list(ks) for ks in combinations(range(i),2) if ablate(ks)==v['frozen']]
            controls = {key:check.choose(q,[r for r in check.records if test(r)])[0]
                        for key,test in [('wins',lambda r:r[2]),('losses',lambda r:not r[2]),
                            ('other_actions',lambda r:r[1]!=v['frozen']),
                            ('same_action',lambda r:r[1]==v['frozen'])]}
            rows.append(dict(index=i,launch=v['launch'],leg=v['k'],online=action,frozen=v['frozen'],
                matched=changes['paid'] if changes else None,controls=controls,erase=singles or pairs))
        check.records.append((q,action,c['legal']))
    assert len(rows)==s['summary']['online']['changed']
    return dict(rows=rows,pins=J.L.W.T.G.B.A.pins([Path(__file__),Path(J.__file__),src,J.R.BANK]))


if __name__=='__main__':
    ROOT.mkdir(exist_ok=True)
    s = report()
    _write(ROOT/'summary.json',s)
    for r in s['rows']:
        print(dict(r,erase=r['erase'][:4]),len(r['erase']))
