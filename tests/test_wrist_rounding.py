import json

import numpy as np

from scripts.continual import wrist_rounding as wr


def test_clock_decides_the_rounded_command_in_all_eight_mixes():
    x,table = wr.compare()
    assert abs(x[0][0]-x[1][0])/30 < .00025
    for mask,v in table.items():
        assert v['target']==[-10,0,-12+int(mask[0])]
        assert (v['raw']>=4.5)==(mask[0]=='1')


def test_one_command_in_each_direction_in_swapped_and_original_histories():
    for k in (0,1):
        record = json.loads((wr.ROOT/f'branch-{k}.json').read_bytes())
        assert all(wr.job.base.digest(p)==h for p,h in record['pins'].items())
        past = wr.read(wr.FILES[k])
        now = wr.read(wr.ROOT/f'branch-{k}.json.gz')
        assert past[0]==now[0]
        s = record['result']
        assert s==wr.horizon.same(past[1],now[1])
        assert s['altered']==15 and s['delta']==3*(2*k-1)
        assert s['one']['thresholds']==[2+3*k]*5
        a,b = (np.array([t['issued'] for t in y[1]['trace']])/wr.STEP for y in (past,now))
        i = next(j for j,t in enumerate(past[1]['trace']) if t['i']==15)
        np.testing.assert_array_equal(a[:i],b[:i])
        np.testing.assert_array_equal(b[i]-a[i],[0,0,0,1-2*k,0])
        assert abs(b[i+5,3]-a[i+5,3])==6
