import json
import numpy as np

from scripts.continual import arm_swap as swap


def test_only_profile_intervention_before_first_action_difference():
    for g,j,m,s in swap.JOBS:
        data = json.loads((swap.ROOT/f'{m}.json').read_bytes())
        recipient = swap.read(swap.path(g,j,m))
        donor = swap.read(swap.path(g,j,s))
        rows = swap.read(swap.ROOT/f'{m}.json.gz')
        assert rows[:j]==recipient[:j]
        assert rows[j]['local_body']==recipient[j]['local_body']
        np.testing.assert_allclose(data['body'],donor[j]['local_body'],rtol=0,atol=1.e-9)
        for a,b,c in zip(recipient[j]['trace'],rows[j]['trace'],donor[j]['trace'],strict=True):
            assert a['obs']==b['obs'] and a['encoder']==b['encoder']
            if a['issued']!=b['issued']:
                assert b['issued']==c['issued'] and a['i']==(5 if g==2 else 14)
                np.testing.assert_allclose(b['choice']['body'],c['choice']['body'],rtol=0,atol=1.e-9)
                break
        else:
            raise AssertionError("No exchange effect")


def test_swapping_body_alone_is_directional():
    for g,j,m,s in swap.JOBS:
        data = json.loads((swap.ROOT/f'{m}.json').read_bytes())
        assert all(swap.job.base.digest(k)==h for k,h in data['pins'].items())
        rows = swap.read(swap.ROOT/f'{m}.json.gz')
        donor = swap.read(swap.path(g,j,s))[j]
        diff = [a['i'] for a,b in zip(rows[j]['trace'],donor['trace'],strict=True)
                if a['issued']!=b['issued']]
        assert (diff[0] if diff else None)==(15 if m=='always' else None)
        actual = swap.horizon.same(swap.read(swap.path(g,j,m))[j],rows[j])
        assert actual==data['result']
        assert actual['delta']==dict(always=0,once=-3,prior=1,online=-1)[m]
