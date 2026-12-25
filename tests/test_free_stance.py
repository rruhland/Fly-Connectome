import json
import numpy as np
from scripts.continual import free_stance as fs


def test_deficit_is_minimum_componentwise_head_start():
    ref = np.array([.2,-.5,-.3,.2,0.])
    code = np.array([1.,-.1,-1.,-.3,0.,.02,.01,-.03,0.,.01,17.5])
    cap = np.array([.04,.05,.035,.02,.03])
    starts = fs.starts(ref,code,cap)
    np.testing.assert_array_equal(starts['usual'],ref)
    np.testing.assert_allclose(starts['full']+4*code[5:10],code[:5])
    travel = cap*13
    np.testing.assert_allclose(abs(starts['full']-starts['deficit']),
                               np.minimum(travel,abs(starts['full']-ref)))


def test_measured_saves_include_displaced_and_denied():
    stats = json.loads((fs.ROOT/'results.json').read_text())['stats']['all']
    original,full = (stats['stats'][k] for k in ('original','full'))
    assert stats['n']==66 and full['rescues']==24
    assert sum(full['rejected'].values())==4
    for k in ('nominal','stable'):
        assert full[k]['total']==original[k]['total']+len(full[k]['saved'])-len(full[k]['lost'])
