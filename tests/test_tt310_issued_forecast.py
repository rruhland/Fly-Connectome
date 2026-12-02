import numpy as np

from scripts.experimental import tt310_issued_forecast as trace
from scripts.experimental import tt310_issued_forecast_report as report
from scripts.experimental.tt4_transfer_trial import _read


def test_integrate_relative_controls_with_stock_clipping():
    q=np.array([.01,-.02]);step=np.array([.04,.02]);u=np.array([[.5,-.8],[-.7,.7]])
    r=trace.schedules(q,u,step,np.array([-.2,-.03]),np.array([.025,.25]))
    np.testing.assert_allclose(r[:2],[[.025,-.03],[-.003,-.016]],rtol=0,atol=1e-12)
    np.testing.assert_array_equal(r[-1],r[1])


def test_fixed_exercised_pairs_recover_sign_without_native_substitution():
    d=_read(trace.ROOT/'results.json')
    assert len(d['rows'])==5 and d['no_native_control_changes']
    for s in d['contrasts']:
        assert not s['models']['planned']['signed_axis_agrees']
        assert s['models']['issued']['signed_axis_agrees']
        assert s['models']['issued']['paired_error_mps']<s['models']['planned']['paired_error_mps']
    for x in d['rows']:
        assert x['official_legal'] and x['models']['near_contact_check']['native_error_mps']<1e-8
        assert x['issued_max_center_error_same_fk_m']<.00006


def test_signed_contrast_does_not_fill_a_predicted_miss_with_zero():
    a=dict(id=9046,native=[0,2,0],optical=None,models={'issued':{'outgoing':None}})
    b=dict(id=9046,native=[0,1,0],optical=None,models={'issued':{'outgoing':[0,1,0]}})
    assert report.contrast(a,b,1)['models']['issued'] is None

