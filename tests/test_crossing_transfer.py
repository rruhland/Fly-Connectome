from types import SimpleNamespace

import numpy as np

from scripts.continual import crossing_transfer as experiment, crossing_edit_score as score


def test_cue_and_first_revision_only():
    history = []
    def change(x,y):
        history.append((x,y))
        return np.ones(6),.5
    def revise(train,key,tape,delta,gain):
        assert np.all(delta==1)
        out = tape.copy()
        out[4:] += gain
        return out
    motor = SimpleNamespace(recall=lambda *args:np.zeros((46,5)))
    cuts = SimpleNamespace(worker=SimpleNamespace(base=SimpleNamespace(motor=motor)),
                           revise=SimpleNamespace(K=4,change=change,revise=revise))
    packet = [10,11,12,13,14]
    planned = experiment.from_prefix(cuts,(),np.zeros(7),3,.3,packet)
    assert np.all(planned[:4]==0.) and np.all(planned[4:]==.15)
    long = experiment.from_prefix(cuts,(),np.zeros(7),7,.3,packet)
    assert np.all(long==0.) and history==[(10,14)]


def test_all_assigned_and_no_filled_missing_measurements():
    result = score.archive.read(experiment.ROOT/'trials.json.gz')
    assert len(result['rows'])==140 and len(result['pilot'])==24
    assert all(score.archive.digest(name)==pin for name,pin in result['pins'].items())
    for r in result['rows']+result['pilot']:
        assert r['decision']>4
        if r['active']:
            assert r['first']>=r['decision']
            assert r['recovery'] is None or r['recovery']>=r['decision']+9
    totals = score.summarize(result['rows'])
    assert totals['edited']==35 and totals['reissues']==630
    assert totals['awards']['toward']['sustained_save']==4
    assert totals['awards']['toward']['losses']==[0,0,0]
    assert sum(r['crossing'] is None for r in totals['fired'])==2
