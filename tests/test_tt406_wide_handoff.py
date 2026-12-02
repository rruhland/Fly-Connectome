from scripts.experimental import tt406_wide_handoff as t
from scripts.experimental.tt406_handoff_report import coverage


def test_protocol_strictly_separates_old_and_scoped_physical_cards():
    p=t.seal()
    decks=p['decks']
    ids=[[c['id'] for c in deck['assessment']] for deck in decks.values()]
    assert list(map(len,ids))==list(t.N.values())
    assert len(set(sum(ids,[])))==sum(t.N.values())
    assert all(c['id'] not in set(sum(ids,[])) for deck in t.incumbent.seal()['decks'].values()
               for c in deck['assessment'])


def test_native_coverage_keeps_wide_miss_and_counts_only_actual():
    rows=[{'receive_line':{'xyz':[-.28,-1.1,1.1]},'grade':'untouched'},
          {'receive_line':{'xyz':[.30,-1.1,1.25]},'grade':'paid'},
          {'receive_line':None,'grade':'no_legal_feed'}]
    d=coverage(rows)
    assert (d['left_offers'],d['left_paid'],d['right_offers'],d['right_paid'],d['right_high_paid'])==(1,0,1,1,1)
    assert 'middle_offers' not in d
