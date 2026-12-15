import numpy as np
from scripts.continual import serve_stream as stream,serve_stream_score as optical
from scripts.continual import serve_games as live


def test_export_has_no_roster_or_future_observations():
    with np.load(stream.BANK) as data:
        assert set(data)=={'features','legal'}
        assert data['features'].shape==(80,11)
        assert np.count_nonzero(~data['legal'])==17
    r = optical.report()
    assert r==live._read(stream.ROOT/'results.json')
    assert (r['changed'],r['legal'],r['starts'])==(10,60,64)


def test_arm_requires_incoming_crossing_and_only_one_decision():
    gate = stream.Gate()
    q = np.zeros(5)
    approach = np.array([.1,.27,1.35,.1,-4.,-.7])
    cue = approach.copy()
    cue[1] = .12
    assert gate.command(cue,q,q) is None
    assert gate.command(None,q,q) is None
    assert gate.command(approach,q,q) is None and gate.armed
    gate.command(cue,q,q)
    index = gate.neighbor
    assert index is not None
    gate.command(cue+np.array([.3,0,0,0,0,0]),q,q)
    assert gate.neighbor==index
    gate.onset()
    assert gate.closed and gate.command(cue,q,q) is None
    gate.reset()
    assert not gate.armed and gate.neighbor is None and gate.count==0


def test_prefix_before_decision_and_movement_continuity():
    gate = stream.Gate()
    inactive = stream.Gate(False)
    tracked = 0
    for i,p,w,lead in optical.test.cap.entries(set()):
        gate.reset()
        inactive.reset()
        issued = []
        for h in w['pre']:
            assert inactive.command(h['x'],h['q'],h['ref']) is None
            u = gate.command(h['x'],h['q'],h['ref'])
            if u is not None:
                issued.append(u[:5])
        assert gate.neighbor==inactive.neighbor and inactive.onset() is None
        suffix = gate.onset()
        if issued:
            assert len(issued)==lead
            np.testing.assert_array_equal(np.vstack((issued,suffix)),gate.tape[:lead+32])
            tracked += 1
        else:
            assert suffix is None
    assert tracked==5


def test_live_pair_on_disjoint_cards():
    deck = live._read(live.Deck.DECK)
    live.Deck(0).validate(deck['deck'])
    data = live._read(live.ROOT/'results.json')
    assert all(live.digest(f)==v for f,v in data['pins'].items())
    assert len(data['rows'])==16
    for k in live.ROLES:
        p = data['players'][k]
        assert p['outcomes']['arm_fault']==16
        assert data['checks'][k]['earned']==p['replies'][0]
        assert p['total']==sum(p['scores'])
        assert all(t['prior']==103 for t in data['checks'][k]['records'])
    assert sum(row['delta'] for row in data['rows'])==data['players']['nearest']['total']-data['players']['stock']['total']
