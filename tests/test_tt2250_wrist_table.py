from pathlib import Path
import sys
import pytest

limit = sys.getrecursionlimit()
sys.setrecursionlimit(max(limit,5000))
from scripts.experimental import tt2257_wrist_cross_audit as audit
from scripts.experimental import tt2259_opening_audit as opening
from scripts.experimental.tt4_transfer_trial import _read, _hash
sys.setrecursionlimit(limit)

X, G, S = audit.cross, audit.G, audit.S
P = S.pilot
scores = X.A.scores


def test_wrist_only_roster_and_paired_recount():
    result = _read(scores.SUMMARY)
    assert result['script']==_hash(Path(scores.__file__))
    assert result['protocol']==_hash(S.PLAN)
    assert result['witness']==_hash(Path(scores.replay.__file__))
    assert P.target.calibrate()['checkpoint']==_read(P.FIT)
    assert result['fresh']['scores']==[0,0,4,3,11,0,5,0] and not result['passed']
    assert result['pilot']['scores']==[2,2,2,0,2,0,1,1]
    assert set(P.checked()['fingerprints'].values()).isdisjoint(S.checked()['fingerprints'].values())
    for k,panel,cap in [('fresh',S,float('inf')),('pilot',P,G.CAP)]:
        deck = panel.checked()
        commands = 0
        for i,row in enumerate(result[k]['games']):
            assert row['source']==_hash(panel.path(i))
            g = _read(panel.path(i))
            assert row['score']==g['returns']==result[k]['scores'][i]
            assert row['frozen_change'] is None
            assert g['fit']==_hash(P.FIT)
            state = S.start(i) if panel is S else _read(G.pairs.START)
            assert g['before']==G.panel.digest_json(state)
            opening,_ = audit.prior.audit.audit(g,deck,cap)
            if panel is S:
                assert row['replay']==_hash(S.evidence(i))
                r = _read(S.evidence(i))
                assert r['source']==row['source']
                assert g['points'][-1]['reason']=='arm_fault'
            else:
                old = _read(G.path('retained',i))
                assert opening==audit.prior.audit.audit(old,deck,cap)[0]
                assert row['change']==audit.prior.divergence(old,g)
                r = g
            for point,rec in zip(g['points'],r['records'],strict=True):
                assert point['rgb']==rec['rgb']
                n = len(point['actions'])
                assert n==len(rec['encoders'])==len(rec['stock'])
                assert len(rec['packets'])==(n+1)//2
                commands += n
        assert commands==result[k]['commands']


def test_reconstruct_from_public_wrist_record():
    g = _read(S.path(7))
    change,onsets = scores.compare(g,_read(S.evidence(7)),S.start(7))
    assert change is None and onsets==_read(scores.SUMMARY)['fresh']['games'][7]['onsets']


def test_span_guard_and_cross_scan():
    for module in (X.A,X.scan):
        assert all(_hash(Path(k))==v for k,v in _read(module.PLAN)['pins'].items())
        with pytest.raises(ValueError,match='too little angle'):
            module.calibrate()
    d = X.calibrate()
    assert d['checkpoint']['count']==14 and d['held']==8
    assert d['held_px']<.14<d['all_px']<d['prior_px']
    report = audit.report()
    assert report==_read(audit.SUMMARY) and not report['passed']
    assert report['old']['scores']==_read(scores.SUMMARY)['fresh']['scores']
    assert report['new']['zero']==4
    assert all(g['angle']<.03 for g in report['games'])


def test_hybrid_opening_exact_subset():
    result = opening.report()
    assert result==_read(opening.SUMMARY) and not result['passed']
    assert result['exact']==7 and result['saved']==result['lost']==1
    mismatch, = [r for r in result['games'] if not r['exact']]
    assert mismatch['id']==7694 and mismatch['hybrid']==mismatch['wrist']=='legal'
    assert mismatch['differences']['ball']<3.e-15
    assert sum(r['median_mm'][0]<r['median_mm'][1] for r in result['games'] if r['exact'])==5
