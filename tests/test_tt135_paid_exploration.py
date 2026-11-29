import numpy as np

from scripts.experimental.tt135_paid_exploration import Values, NAMES, discovery
from scripts.experimental.tt135_exploration_report import threshold_points


def record(x, choice=None, paid=False, issued=0):
    return dict(key=x.tolist(), choice=choice, paid=paid, issued=issued)


def test_missed_context_moves_to_another_option_and_keeps_a_paid_one():
    x = np.zeros(16)
    options = {k:(j,None) for j,k in enumerate(NAMES)}
    start = [record(x)]
    assert Values(start).pick(x,options,'feedback',False)==NAMES[0]
    memory = [record(x,NAMES[0],False,1)]
    assert Values(start,memory).pick(x,options,'feedback',False)==NAMES[1]
    memory += [record(x,NAMES[1],True,4)]
    assert Values(start,memory).pick(x,options,'feedback',False)==NAMES[1]
    assert Values(start,memory).pick(x,options,'feedback',True)==NAMES[1]
    assert Values(start,memory).pick(x,options,'schedule',False)==NAMES[2]
    for r in memory:
        r['paid'] = not r['paid']
    assert Values(start,memory).pick(x,options,'schedule',False)==NAMES[2]
    assert Values(start,memory).pick(x+9,options,'feedback',False) is None
    start.append(record(x,paid=True))
    assert Values(start,memory).pick(x,options,'feedback',False) is None


def test_only_a_physically_matched_issued_rescue_counts():
    q = dict(same_incoming=True, issued=True, initial=False, stock=False, experiment=True)
    def test_for(ch):
        return discovery(dict(trials=[dict(id=7776,matched={'feedback':q | ch})]),'feedback')
    assert test_for({})=={7776}
    for k in ('same_incoming','issued','experiment'):
        assert not test_for({k:False})
    for k in ('initial','stock'):
        assert not test_for({k:True})
    assert threshold_points([0,1,1,4])==dict(first_point_reaching_1_2_5=[2,4,None],points_until_1_2_5_cumulative=[2,3,4])
