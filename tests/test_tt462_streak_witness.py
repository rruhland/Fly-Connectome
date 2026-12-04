import pytest

from scripts.experimental import tt462_streak_match as match
from scripts.experimental import tt462_streak_witness as witness


def event(kind,t,**kw):return dict(kind=kind,time=t,**kw)


def test_separate_serve_neutralities_and_terminal_score():
    e=[event('legal_return',1.,side=1),event('legal_return',2.,side=-1),event('legal_return',3.,side=1),
       event('point',4.,winner=1,reason='second_bounce'),event('separation',4.,collider='table')]
    s=witness.native_stats(e);a=witness.update_count(8,s)
    assert s['near']==1 and s['far']==1 and s['answered']==0 and s['near_score_times']==[3.]
    assert a['closing']==a['next_opening']==9 and a['reason']=='opponent_miss'
    b=witness.update_count(9,witness.native_stats([event('point',1.,winner=-1,reason='own_half')]))
    assert b['reason']=='no_playable_feed' and b['next_opening']==9
    c=witness.update_count(9,witness.native_stats(e[:3]+[event('legal_return',4.,side=-1),event('point',5.,winner=-1)]))
    assert c['closing']==10 and c['next_opening'] is None and c['reason']=='arm_fault'


def test_native_point_allows_only_same_time_nonscoring_separation_tail():
    a=event('point',2.,winner=1)
    assert witness.terminal_event([a,event('separation',2.)])==a
    with pytest.raises(ValueError):witness.terminal_event([a,event('separation',2.1)])
    with pytest.raises(ValueError):witness.terminal_event([a,event('legal_return',2.,side=-1)])
    with pytest.raises(ValueError):witness.terminal_event([a,event('point',2.,winner=-1)])


def test_playable_timeout_is_not_a_completed_capital_count():
    e=[event('legal_return',1.,side=1),event('legal_return',2.,side=-1),event('timeout',3.)]
    a=witness.update_count(8,witness.native_stats(e))
    assert a['unresolved'] and a['closing'] is None and a['next_opening'] is None


def test_independent_serve_recipe_reproduces_fixture_and_new_continuations():
    p=witness._read(match.PLAN)
    for stream in ('witness',0,4):
        for idx in (0,1,2):
            assert witness.required_serve(p,stream,idx)==match.serve(p,stream,idx)
        cards=[witness.required_serve(p,stream,i)[0] for i in range(3)]
        assert [c['index'] for c in cards[1:]]==[1,2]
        assert len({c['seed'] for c in cards})==3 and len({c['reply_seed'] for c in cards})==3


def test_real_witness_keeps_two_earned_wins_and_stops_at_first_playable_arm_fault():
    d=witness._read(match.stream_path('witness'));opening=0
    for i,row in enumerate(d['points']):
        s=witness.native_stats(row['events']);c=witness.validate_record({'stats':s},row,opening)
        assert c['closing']==[2,3,6][i]
        opening=c['next_opening']
    assert opening is None and d['returns']==6
