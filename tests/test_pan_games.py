import numpy as np
from scripts.continual.pan_games import acquire,Preparation,Motor,pan
from scripts.continual.pan_deck import Deck,BANK,_read
from scripts.continual import gap_forecast_score as gap


def test_reserved_launches_are_independent():
    d = Deck(0)
    d.validate(_read(d.DECK)['deck'])
    assert len(_read(d.DECK)['deck']['assessment'])==16


def test_deployed_bank_matches_practiced_predictions():
    _,d = gap.source.load()[0]
    p = acquire()
    with np.load(BANK) as f:
        assert set(f.files)=={'launch','estimate','onset','gap'}
    with np.load(gap.ROOT/'predictions.npz') as f:
        expected = f['predictions'][gap.ROLES.index('both')]
    for j,k in enumerate(('estimate','onset')):
        predictions = np.stack([model.predict(x,None) for x in d[k]
                                for model in [p.early if j==0 else p.late]])
        np.testing.assert_allclose(predictions,expected[:,j],atol=1.e-10)


def test_unpaid_cue_is_ignored():
    a = Preparation(None,'pan')
    a.paid = False
    assert a.command([.1,.1,1.4,0.,-4.,0.],None,None) is None
    assert not a.seen
