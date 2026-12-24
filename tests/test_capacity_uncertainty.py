import json
import numpy as np
from scripts.continual import capacity_uncertainty as study


def test_uncertainty_never_adds_capacity():
    single=json.loads((study.cap.ROOT/'results.json').read_text())['records']
    groups=json.loads((study.ROOT/'results.json').read_text())
    assert study.compute(11)==groups['11']
    for n,row in groups.items():
        assert row.keys()==study.GROUPS.keys()
        fixed=[r for r in single if r['n']==int(n) and r['rule']=='smooth']
        assert len(fixed)==4
        all_speeds=np.array(row['all']['speeds'])
        for k,variants in study.GROUPS.items():
            speed=np.array(row[k]['speeds'])
            for r in fixed:
                if (r['flex'],r['swap'],r['swap']) in variants:
                    assert (speed<=np.array(r['speeds'])+1e-7).all()
            if set(variants)<=set(study.GROUPS['all']):
                assert (all_speeds<=speed+1e-7).all()
            expected=[int((speed>=study.cap.need(int(n),e)).sum()) for e in study.cap.LEVELS]
            assert expected==row[k]['phases']
