import numpy as np
from scripts.continual import grip_recall_score as s


def test_reserved_slots_are_interleaved():
    order = s.sequence()
    assert sorted(order)==s.prior.BLOCK
    for i in range(4):
        assert sorted(order[4*i:4*i+4])==[(a,i) for a in range(4)]
        assert sorted((a+i)%4 for a in range(4))==list(range(4))
    s.job.deck.validate(s._read(s.job.deck.DECK)['deck'])


def test_no_unchosen_information():
    data = s._read(s.ROOT/'results.json')
    order = s.sequence()
    x = dict(zip(order,data['features'],strict=True))
    prior = s._read(s.h.ROOT/'results.json')['samples']
    for role,records in data['records'].items():
        # An attempt to read counterfactual feedback would raise KeyError.
        path = {(r['slot'],r['round'],r['policy']):s._read(
            s.job.folder(r['slot'],r['policy'])/f"fixed-{r['round']:02}.json.gz") for r in records}
        order_used = s.prior.BLOCK if role=='blocked' else order
        assert records==s.history('cold' if role=='blocked' else role,order_used,x,prior,path)
        for z in records:
            if z['write'] and role in ('wins','faults'):
                assert z['write']['legal']==(role=='wins')


def test_native_grip_recount():
    d = s._read(s.ROOT/'results.json')
    assert d==s.report()
    assert d['checks']==s.gate(d['stats'])
    for g in d['stats'].values():
        assert g['outcomes']['arm_fault']==16
        assert g['total']==g['first']+g['later']
        assert sum(g['by_twist'])==g['total']
        assert g['replies'][0]+g['outcomes'].get('opponent_miss',0)==g['total']
        assert np.median(g['scores'])==g['median']
