"""CL1646. Test causal prediction, memory, shifted clocks and fixed trace grading."""
from dataclasses import asdict
from hashlib import sha256
import json

import pytest

from scripts.continual import receipt_cadence as clock, receipt_cadence_score as score


def test_batch_clock_and_availability_bounds():
    learner = clock.Session()
    learner.start([-48.,-16.])
    assert learner.read(0.,[]) is None
    p = learner.read(34.,[12.,24.])
    assert p['age'] == p['lag'] == 10.
    assert learner.read(68.,[]) is None
    q = learner.read(102.,[57.,98.])
    assert q['lag'] == 11. and q['contradiction']
    assert learner.carry.upper == 4.
    with pytest.raises(ValueError):
        learner.read(101.,[])
    with pytest.raises(ValueError):
        learner.read(110.,[120.])
    with pytest.raises(ValueError):
        learner.read(111.,[98.])
    with pytest.raises(ValueError):
        learner.read(112.,[100.,99.])


def test_phase_and_long_fallback():
    # The minimum learned repeat spacing, rather than the absolute clock,
    # determines when a shorter prediction can still be used.
    state = clock.Evidence()
    state.bound(0.,33.,28.)
    state.record(32.,None)
    state.record(48.,12)
    assert not state.predict(10.,1)['learn']
    state.record(48.,13)
    assert state.predict(10.,1)['learn'] and not state.predict(10.,1)['long']
    assert not state.predict(10.,11)['learn']
    assert not state.predict(10.,5)['shift']
    assert not state.predict(10.,None)['learn']
    state.record(48.,8)
    assert not state.predict(10.,1)['regular']
    assert not state.predict(10.,1)['learn']


def test_reset_and_first_ten_freeze():
    packets = list(score.synthetic(2,'same'))
    learner = clock.Session()
    for row in packets:
        learner.read(row['read'],row['frames'])
        if learner.seen >= 10:
            break
    initial = asdict(learner.ten)
    for p in packets[packets.index(row)+1:]:
        learner.read(p['read'],p['frames'])
    assert learner.ten.repeats == 0 and learner.carry.repeats == 9
    assert initial == asdict(learner.ten)
    assert learner.reset == learner.carry
    evidence = asdict(learner.carry)
    learner.start()
    assert learner.stamp is learner.since is learner.previous is None
    assert learner.seen == 0 and learner.reset == learner.ten == clock.Evidence()
    assert evidence == asdict(learner.carry)


def test_no_outcome_or_future_input():
    packets = list(score.synthetic(5,'permuted'))
    full = score.chronological(clock.Session(),[],packets)
    for end in range(55,70):
        partial = score.chronological(clock.Session(),[],packets[:end])
        assert partial[:-1] == full[:len(partial)-1]
        last = full[len(partial)-1]
        # An empty last batch resolves the previous read's delivery outcome.
        assert partial[-1] == (dict(last,outcome='censored') if packets[end-1]['frames'] else last)
    # A visible ball, a false label or the trial's time origin cannot change timing.
    altered = [dict(p,point=False,pair=True,read=p['read']+1000.,
                    frames=[t+1000. for t in p['frames']]) for p in packets]
    for a,b in zip(full,score.chronological(clock.Session(),[],altered),strict=True):
        for key in clock.MODES:
            assert a[key] == b[key]
        assert a['age'] == pytest.approx(b['age'])


def test_same_intervals_reordered():
    def gaps(key):
        rows = list(score.synthetic(3,key))
        times = [t for p in rows for t in p['frames']]
        return [b-a for a,b in zip(times,times[1:])]
    reference = gaps('same')
    permuted = gaps('permuted')
    assert reference != permuted and sorted(reference) == pytest.approx(sorted(permuted))
    assert reference == gaps('lag')
    assert sum(t>40. for t in gaps('faster_repeat')) == 15


@pytest.fixture(scope='module')
def replay():
    data,pins = score.compute()
    log = score.ROOT/'forecasts.json.gz'
    pins[str(log)] = sha256(log.read_bytes()).hexdigest()
    report = json.loads((score.ROOT/'results.json').read_bytes())
    assert pins == report['pins']
    assert data == score.read(log)
    assert score.summarize(data) == report['stats']
    return data,report['stats']


def test_desk_carry(replay):
    data,stats = replay
    first = data['desk'][3]['learned']
    assert first['upper'] == pytest.approx(5.31)
    assert first['lower'] == pytest.approx(4.31)
    assert (first['first'],first['last'],first['repeats']) == (12,13,7)
    assert data['desk'][-1]['learned']['repeats'] == 11
    later = stats['desk_later_pair']['all']
    assert later['n']==59 and later['censored']==1
    vals = later['scores']
    assert [vals[k]['useful'] for k in clock.MODES] == [54,17,37,4,35,4]
    assert vals['learn']['empty'] == 0 and vals['learn']['missing'] == 1
    assert stats['desk_first_pair']['all']['scores']['learn']['empty'] == 1


def test_displaced_wins_and_lost_ball(replay):
    data,stats = replay
    assert len(data['sim']) == 240
    natural = stats['natural']['all']['scores']['learn']
    assert natural['useful']==10 and natural['lost']==2
    masked = stats['masked_large']['all']['scores']['learn']
    assert masked['useful']==611 and masked['empty']==0 and masked['missing']==8
    failures = [e['seed'] for r in data['sim'] if r['panel']=='flicker' for e in r['decisions']
                if e['outcome']=='missing' and e['large'] and e['learn']]
    assert failures == [164203,164211,164231]
    # Two frames can arrive at the next exchange without restoring velocity.
    source = score.read(score.FLICKER/"paired-1.json.gz")
    trial, = [z for z in source if z["seed"] == 164211]
    event, = [e for r in data["sim"] if r["seed"] == 164211 for e in r["decisions"] if e["large"]]
    following = trial["trace"][event["index"]+1]["obs"]
    handoff = [bool(d["ball"]) for d in trial["detections"] if d["gate"]["read"] == following["now"]]
    assert handoff == [False, True] and following["samples"] == [None, None]


def test_change_defeats_timing(replay):
    _,stats = replay
    same = stats['same']['all']['scores']
    assert same['learn']['empty']==0 and same['learn']['useful'] > same['reset']['useful']
    for kind in ('permuted','faster_repeat'):
        values = stats[kind]['all']['scores']
        assert values['learn']['new_empty_vs_long'] == 3 and values['long']['empty'] == 0
