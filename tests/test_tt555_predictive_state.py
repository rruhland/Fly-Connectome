import numpy as np

from scripts.experimental import tt555_predictive_state as p


def test_bad_predictive_state_is_saved_not_admitted():
    z=p._read(p.STATS)
    assert len(p.check()['sources'])==88
    assert z['physical_receipt_keys']==473
    assert not z['usable_latent']
    with np.load(p.MODEL) as m:
        assert not m['usable']
        assert m['latent'].shape[1]==p.K


def test_missing_exposure_is_distinct_from_observed_center():
    q=np.zeros(6)
    seen=p.packet(p.ORIGIN,q,q,None,None)
    missing=p.packet(None,q,q,None,None)
    assert np.array_equal(seen[:6],missing[:6])
    assert (seen[6],missing[6])==(1.,0.)
