import json
import math
import numpy as np
from scripts.continual import visual_level as level


def test_unknown_velocity_and_position_cancel():
    t=np.arange(8)/30
    z=.25+.5*t-4.8*t**2
    y=1-2*t+z*math.tan(math.radians(-6))
    m=level.contribution(list(zip(t,y,z)))
    assert math.isclose(level.Vertical(m).read(-3),3,abs_tol=1.e-10)
    assert level.Vertical().read(-3) is None
    assert level.Vertical(m).read(None) is None


def test_counterbalanced_order_preserves_early_failures():
    rows=json.loads((level.ROOT/'results.json').read_text())['rows']
    assert len(rows)==36
    for g in range(4):
        r=[x for x in rows if x['group']==g]
        assert len({(x['seed'],x['angle']) for x in r})==9
        assert r[0]['estimates']['before'] is None
        for prev,x in zip(r,r[1:]):
            assert level.Vertical(prev['memory']).read(x['estimates']['image'])==x['estimates']['before']
