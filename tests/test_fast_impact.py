import json

import numpy as np
import pytest
from scripts.continual import fast_impact as sim,energy_paths as search,tolerant_motion as robust


def test_native_replay_full_and_changed_inputs():
    d = json.loads((sim.ROOT/'results.json').read_text())
    with sim.runtime() as test:
        assert sim.verify(test,d['rows'])['branches']==186
        r = d['rows'][0]
        with pytest.raises(ValueError):
            test(r['params'][:-1],r['commands'])
        with pytest.raises(ValueError):
            test(r['params'],np.full((1,2,5),np.nan))


def test_terminal_position_and_velocity_constraints():
    rng = np.random.default_rng(1280)
    origin = np.array([12,-10,0])
    tape = np.tile(origin,(25,1))
    tape[15:] = [-12,20,-11]
    u = search.smooth(tape,origin,3,15,rng.normal(size=(400,len(tape),3))*10)
    assert (u[:,:3]==origin).all() and (u[:,14:]==tape[-1]).all()
    assert abs(np.diff(u,axis=1)).max()<=8 and abs(np.diff(u,n=2,axis=1)).max()<=8
    assert abs(u).max()<=34 and abs(u-origin).max()<=34


def test_no_setup_or_unlocked_response_in_robust_fork():
    d = json.loads((robust.ROOT/'results.json').read_text())
    assert robust.summary(d['rows'])==d['stats']
    original = {r['seed']:r for r in json.loads(search.SOURCE.read_text())['rows'] if r['panel']=='online'}
    for r in d['rows']:
        x = original[r['seed']]
        p = list(robust.conditions(x))
        np.testing.assert_allclose(p[0],x['params'],rtol=0,atol=1.e-12)
        for k in ['first','second']:
            if k not in r:
                continue
            c = r[k]['cut']
            assert r[k]['commands'][:c]==x['commands'][0][:c]
            assert r[k]['commands'][x['length']:]==x['commands'][0][x['length']:]
            assert np.array_equal(np.array(r[k]['commands'])[:,::4],np.array(x['commands'][0])[:,::4])
            assert r[k]['train']==r[k]['progress'][-1]
