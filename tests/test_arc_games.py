import numpy as np
from scripts.continual import arc_games_score as audit,credit_cue as cue


def test_optical_reversal_respects_award_order():
    incoming = [0.,-1.2,1.,0.,-2.,0.]
    later = [0.,.08,1.,0.,-2.,0.]
    log = [[1,incoming,[],True],[2,later,[],True],[3,later,[],True]]
    result = cue.observe(log,2,lambda x:[0.,1.4,.35])
    assert result['original']==[1,True]
    assert result['credit']==[3,True] and result['both']==[3,True]
    assert result['band']==[2,True]


def test_fresh_trajectory_receipts():
    seeds = set()
    for k in range(2):
        deck = audit.Deck(k)
        report = audit.report(k)
        assert report==audit._read(deck.root/'results.json')
        stamps = audit._read(deck.DECK)['deck']['fingerprints']
        assert seeds.isdisjoint(stamps.values())
        seeds.update(stamps.values())
        assert len(report['comparison']['records'])==16
        for p in report['panels'].values():
            assert p['outcomes']['arm_fault']==16
            assert sum(p['scores'])==p['total']==p['replies'][1]
            assert np.median(p['scores'])==p['median']
        for r in report['comparison']['records']:
            if r.get('premature'):
                assert r['net']<=0


def test_phase_audit_includes_all_earned_replies():
    out = cue.report()
    saved = cue._read(cue.ROOT/'results.json')
    assert all(saved[k]==v for k,v in out.items())
    for p in out['panels']:
        assert len(p['signals'])>=len(p['shots'])
        assert len(p['values'])==len(p['change'])==3
        assert p['rules']['original']['changed']==[]
