from collections import Counter
from pathlib import Path

from scripts.experimental import tt363_local_invites as t


def test_only_third_far_request_is_changed():
    p=t._read(t.PLAN)
    for invite in p['invites']:
        c=p['feeds'][str(invite['source_id'])]['card']
        for leg in range(5):
            stock=t.ORIGINAL(c,leg)
            made=t.aimed(invite,c,leg)
            if leg==t.LEG:
                assert made[0]==dict(invite['new_option'],rank=0)
                assert made[1:]==[dict(q,rank=j+1) for j,q in enumerate(stock)]
            else:assert made==stock


def test_actual_denominator_and_insufficient_peer_support():
    p=t._read(t.PLAN);s=t._read(t.RESULT)
    assert s['protocol_sha256']==t._hash(t.PLAN) and len(s['rows'])==s['n']==6
    assert len({r['seed_363'] for r in p['invites']})==6
    assert Counter(r['source_id'] for r in p['invites'])=={15745:4,7417:1,5835:1}
    assert not s['opens_active'] and s['distinct_proved_contexts']==[15745]
    assert sum(r['actual_witnessed_neighbor'] for r in s['rows'])==1
    assert sum(r['arrival']==p['original_target_arrival'] for r in s['rows'])==3
    assert all(r['prefix_same'] and r['actual_legal_far'] for r in s['rows'])
    for r in s['rows']:
        f=Path(r['receipt']);d=t._read(f)
        assert t._hash(f)==r['sha256'] and d['protocol_sha256']==t._hash(t.PLAN)
        assert d['request']['commit_time_s']<d['offer']['far_contact']['time']
