import pytest

from scripts.continual.motion_forks import choose, fork, play, previous


def test_countdown_can_outlive_cue_but_cannot_outlive_permission():
    def read(n,stop=False):
        return dict(effect={'n':n},started=True,stopped=stop,estimate=(2 if n==1 else 8)/30)
    trace = [read(0), read(1), read(2), read(2,True)]
    assert choose(trace,2)==1
    assert choose(trace,0)==2
    assert choose(trace,-1) is None


def test_same_actions_and_encounter_until_intervention():
    import shutil
    if not shutil.which('node'):
        pytest.skip("Node required for replay")
    row = next(r for r in play.read(previous.ROOT/'case-0.json.gz') if r['role']=='reset')
    with play.engine('motion_forks') as step:
        src = fork(step,row)
        t = choose(row['trace'],0)
        assert t is not None
        test = fork(step,row,t,-4)
    assert src['hits']==row['contacts']
    assert test['face'][:t+1]==src['face'][:t+1]
    assert test['edits'][0][0]==t
    assert all(sum(v.values())==pytest.approx(h['speed']) for h,v in zip(src['hits'],src['breakdown']))
