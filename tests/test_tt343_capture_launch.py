from pathlib import Path

import numpy as np

from scripts.experimental import tt343_capture_launch as t
from scripts.experimental.tt4_transfer_trial import _hash, _read
from scripts.experimental.tt19_view_full_game import digest_json


def test_absolute_knots_stay_within_known_actuator_bounds():
    ref=np.zeros(6);lo=np.full(6,-1);hi=np.full(6,1);cap=np.full(6,.03)
    seeds=t.propose(ref,lo,hi,cap,7,14)
    assert seeds.shape==(12,2,6)
    assert np.all(seeds[:,:,5]==0)
    assert len(np.unique(seeds.reshape(12,-1),axis=0))==12
    traj=[t.goals(ref,a,b,cap,lo,hi,7,14) for a,b in seeds]
    assert all(v.shape==(t.H,6) and (np.abs(v)<=1).all() for v in traj)


def test_all_early_native_probes_retain_held_reserve_and_actual_stock():
    p=t.sealed(); d=_read(t.RESULT)
    assert d['complete'] and d['protocol']==_hash(t.PLAN)
    scope={(v['release'],v['leg']):v for v in p['cases']}
    assert not set(t.HELD)&set(scope)
    assert [v['paid'] for v in d['rows']]==[False,False,True,True]
    assert [v['answered'] for v in d['rows']]==[False,False,True,True]
    for v in d['rows']:
        i,j=v['id'],v['leg']; view=scope[(i,j)]
        _, stock, _ = t.prev.archived(Path(view['source']),i)
        r=_read(Path(v['tape']))['rows'][0]
        assert v['hash']==_hash(Path(v['tape']))
        assert v['same_actual_target'] and v['eligible_prior_feed'] and v['target_legal_delivery']
        assert v['prefix_preserved'] and v['first_command_change'] is None
        n=len(r['actions'])
        assert np.asarray(r['actions']).tobytes()==np.asarray(stock['actions'][:n]).tobytes()
        expected=[v for v in stock['events'] if v['time']<=n*t.DT+1e-8]
        assert digest_json(r['events'])==digest_json(expected)
        far=stock['placements']['delivered'][j]['far_contact']['time']
        first=min(s['tick'] for s in stock['searches'] if s['tick']*t.DT>=far)
        x=v['searches'][0]
        assert x['tick']<first and x['cpu_s']<t.CPU
        assert x['reason']=='no_inboard_legal_launch'
