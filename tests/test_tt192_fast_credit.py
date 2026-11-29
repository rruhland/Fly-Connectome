from scripts.experimental.tt192_fast_credit import matched, offer

import numpy as np


def test_matched_long_group_preserves_count_and_rally_phase():
    short, near, wrong_size, wrong_phase = [('live',n,k) for n,k in ((432,1),(438,1),(433,1),(432,2))]
    pool={k:dict(short=k==short) for k in (short,near,wrong_size,wrong_phase)}
    refs={k:[(np.zeros(16),None,k)]*(5 if k==wrong_size else 4) for k in pool}
    assert matched([short],refs,pool)==[near]


def test_one_paid_return_needs_an_actual_landed_rival_reply():
    r=dict(placements=dict(delivered=[dict(near_landed=True)]))
    assert offer(r)==(True,False)
    r['placements']['delivered'].append(dict(far_contact={'step':123},near_bounce=None))
    assert offer(r)==(True,False)
    r['placements']['delivered'][1]['near_bounce']={'step':150}
    assert offer(r)==(True,True)
