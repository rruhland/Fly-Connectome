import json
import math
from scripts.continual import transfer_clock as study


def test_assignment_and_counterfactual_clock():
    d=json.loads((study.ROOT/'results.json').read_text())
    assert d==study.report()
    donors=study.donors()
    before={x['seed'] for x in donors.values()}
    assert len(before)==8
    for r in d['rows']:
        assert r['seed'] not in before
        if 'score' not in r:
            continue
        err=r['errors']
        assert math.isclose(err['actual']-err['zero'],1000*r['applied'],abs_tol=1e-8)
        same=donors[r['group']%4,r['level']]
        assert math.isclose(err['same']-err['zero'],1000*same['delta'],abs_tol=1e-8)
