from pathlib import Path
from scripts.experimental import tt817_mixed_practice as P
from scripts.experimental.tt4_transfer_trial import _read,_hash


def test_mixed_earned_replies_and_actual_high_receipts():
    s = _read(P.ROOT/'summary.json')
    v = _read(P.ROOT/'native-audit.json')
    assert s['protocol']==_hash(P.PLAN)
    assert s['planned']==s['completed']==v['completed']==12
    assert v['no_delivery']==1 and v['paid']==46 and v['replies']==45
    assert len(v['high_patch'])==2 and sum(q['legal'] for q in v['high_patch'])==1
    assert all(q['high_patch']['state'][3]>=1.25 for q in v['high_patch'])
    assert not v['penetration'] and v['samples']==46045
    for r in (s,v):
        assert all(_hash(Path(f))==digest for f,digest in r['files'].items())
    prior = _read(P.PLAN)['start']
    for i in range(12):
        z = _read(P.record_path(i))
        assert z['start']==prior
        assert P.family(z['point']['card'],0)=='ordinary'
        prior = z['end']
    assert s['end']==prior['n']==[106,3128]
