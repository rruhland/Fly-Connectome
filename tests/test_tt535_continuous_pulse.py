import numpy as np

from scripts.experimental import tt535_continuous_pulse as pilot
from scripts.experimental.tt4_transfer_trial import _read
from scripts.experimental.tt19_view_full_game import digest_json


def returns(first, next_own, won=False):
    return dict(target=dict(legal=first, won_on_return=won),
                next_own=None if next_own is None else dict(legal=next_own))


def test_true_payoffs_and_stock_retention():
    double=returns(True, True)
    miss=returns(False, None)
    won=returns(True, None, won=True)
    assert pilot.objective(miss, won)==1
    assert pilot.objective(miss, double)==3
    assert pilot.objective(double, won)==-1
    assert pilot.objective(double, miss)==-5
    assert pilot.objective(double, double)==3


def test_frozen_receipt_assignment_is_group_disjoint():
    plan=pilot.check()
    source={r['key']:r for r in _read(pilot.SOURCES)['rows']}
    groups={}
    for role in ('train','held'):
        choose=[c for c in plan['cases'] if c['split']==role]
        assert sorted(c['index'] for c in choose)==list(range(12))
        assert sum(c['role']=='paid_control' for c in choose)==6
        groups[role]={str(c['id']) for c in choose}
        assert len(groups[role])==12
    assert groups['train'].isdisjoint(groups['held'])
    def fingerprint(role):
        return {digest_json({k:v for k,v in source[c['key']]['shot'].items() if k!='id'})
                for c in plan['cases'] if c['split']==role}
    assert fingerprint('train').isdisjoint(fingerprint('held'))
    assert len(np.unique(pilot.DIRECTIONS[:,1]))==2
    assert np.linalg.matrix_rank(pilot.DIRECTIONS)==2


def test_all_saved_native_branches_preserve_the_registered_receipt():
    plan=pilot.check()
    source={r['key']:r for r in _read(pilot.SOURCES)['rows']}
    saved=[]
    for c in plan['cases']:
        stages=('explore','train') if c['split']=='train' else ('held',)
        for stage in stages:
            row=_read(pilot.ROOT/f"{stage}-{c['index']:02d}.json.gz")
            assert row['case']==c
            raw=source[c['key']]
            cut=raw['receipt'][c['leg']]['cut']
            for role,b in row['branches'].items():
                assert b['incoming']==b['expected']
                first=b['public'][0]
                assert all(first[k]==cut[k] for k in ('t','x','q','ref'))
                assert not b['censored']
                assert b['target']['reward'] is not None
                if role=='zero':
                    t=first['t']
                    assert [u['u'] for u in b['public']]==raw['actions'][t:t+len(b['public'])]
                saved.append((stage,role))
    assert len(saved)==120
