import numpy as np

from scripts.experimental import tt625_body_embedding as T
from scripts.experimental.tt4_transfer_trial import _read


def test_clipping_uses_rates_from_previous_requested_reference():
    q = np.zeros(6)
    targets = np.ones((1,5,5))*T.LIMIT*2.5
    z = T.body_input(q,q,q,targets)
    np.testing.assert_allclose(z[0,15:].reshape(5,5),T.LIMIT*np.array([1,1,.5,0,0])[:,None],atol=1e-12)


def test_affine_body_output_and_fixed_fold_assignments():
    with np.load(T.MODEL) as m:
        assert m["body"].shape==(41,10) and m["ball"].shape==(7,6)
        assert int(m["n"])==10980
    a = _read(T.ROOT/"summary.json")
    b = _read(T.X.ROOT/"summary.json")
    assert [r["value"]["fold"] for r in a["rows"]]==[r["fold"] for r in b["rows"]]
