import gzip
import json
import numpy as np
from scripts.continual import recovery_clock as c,recovery_states as states,recovery_score as score


def test_event_clocks_never_leave_interval():
    obs = [[False,None] for _ in range(20)]
    obs[6][0] = True
    obs[9][1] = [0.,0.,0.,0.,-1.]
    b = c.boundaries(obs,2,14)
    assert (b['recovery'],b['credit'],b['first'],b['cue'])==(2,6,9,14)
    assert b['-32']==2 and b['8']==14


def test_recovery_time_and_prescribed_velocity():
    limits = np.array([[.08]*5,[-2.]*5,[2.]*5])
    code = np.array([.5]*5+[.02]*5+[21.])
    for lead in (0,8,33):
        u = c.tape(code,np.zeros(5),lead,limits)
        assert u.shape==(46+lead,5) and abs(u).max()<=.8
        np.testing.assert_allclose(limits[0]*u[:21+lead].sum(0),code[:5])
        np.testing.assert_allclose(limits[0]*u[20+lead],code[5:10])


def test_all_clocks_keep_the_same_denominator():
    raw = [r for i in range(4) for r in json.loads(gzip.decompress(
        (states.ROOT/f'case-{i}.json.gz').read_bytes()))['rows']]
    values = score.summarize(raw)
    assert values==json.loads((states.ROOT/'results.json').read_text())['stats']['all']
    assert values['n']==65 and values['full_rescues']==24
    assert values['stats']['recovery']['retained']==23 and not values['also_first']
