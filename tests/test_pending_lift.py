import numpy as np

from scripts.continual import pending_lift as trial


def test_cut_before_issuing_move_and_limited_displacement_history():
    # Only the ninth most recent increment is nonzero. The baseline stores
    # eight. Its zero boundary matters for a deadline under half a tick.
    item = dict(issued=[0.]*5,encoder=[0.]*3)
    trace = [item]*12+[dict(item,encoder=[1.,0.,0.])]*9
    a = dict(weights=[[1.]+[0.]*7]*3,h=.125,pending=[0.]*5)
    trace[-1] = dict(trace[-1],issued=[6.]*5,readout=a)
    assert trial.predict(trace,{})==dict(bank=0.,rigid=0.)
    trace[-1] = dict(trace[-1],issued=[1.]*5)
    assert trial.predict(trace,{})==dict(bank=0.,rigid=0.)


def test_forecast_selection_ignores_physics_and_later_revisions():
    def mark(n,cue,stop=False):
        return dict(effect=dict(n=n,cue=cue),stopped=stop,readout={'h':2.})
    assert trial.choices([mark(1,None),mark(1,True),mark(1,True),mark(2,None,True),
                          mark(2,None),mark(2,None)])=={1:'cue',4:'confirmed'}


def test_hold_replay_third_forecasts():
    d = trial.load(trial.ROOT/'results.json',set())
    assert len(d['rows'])==44
    for k in ('cue','confirmed'):
        cell = trial.summary(d['rows'],k)
        assert cell==d['parts']['all'][k]
        assert cell['local'][0]<min(cell['bank'][0],cell['swapped'][0])
        for row in d['rows']:
            if k in row['forecasts']:
                forecast = row['forecasts'][k]
                if 'lead' in forecast:
                    np.testing.assert_allclose(forecast['lead']+forecast['error'],forecast['h']*1000/30)
