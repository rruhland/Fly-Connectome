import json
from scripts.continual import live_roll_score as s


def test_disjoint_openings_and_replacements():
    deck = s.job.deck
    roster = s._read(deck.DECK)['deck']
    deck.validate(roster)
    groups = [set(deck.split(roster,k)['fingerprints']) for k in range(4)]
    assert len(set.union(*groups))==sum(map(len,groups))==32


def test_recount_and_replay():
    d = s.report()
    assert json.loads(json.dumps(d))==s._read(s.ROOT/'results.json')
    assert d['criteria']==dict(transfer=True,precision=False)
    assert d['commands']==3522
    assert [d['panels'][k]['zeros'] for k in s.ROLES]==[5,0,0]
    assert d['panels']['sign']['replies']==[33,34]
    assert all(g['outcomes']['arm_fault']==16 for g in d['panels'].values())
    assert all(m['after'] for m in d['matched']['stay'])
    assert sum(m['delta'] for m in d['matched']['stay'])==12
