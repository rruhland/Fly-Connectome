from contextlib import closing

import numpy as np
import pytest

from scripts.experimental import tt329_partial_runtime as study


def test_opt_in_restores_original_controller():
    original=study.study.Partial
    with study.enabled():
        assert study.study.Partial is study.NativePartial
    assert study.study.Partial is original


def test_associated_forecast_preserves_path_bytes_and_isolated_model():
    with closing(study.study.stock.opponent.arena()) as a:
        current=study.reviewed.BallFlight(a)
        replacement=study.attach(current)
        if current is replacement:
            pytest.skip('Reviewed numerical ABI/compiler is unavailable')
        assert replacement.model is current.model
        assert replacement.data is current.data
        assert replacement.model is not a.model
        p=np.array([.3,-.60,.94]);v=np.array([.08,-3.8,.34]);w=np.array([-24.,17.,2.])
        for bounced in (False,True):
            old=current.path(p,v,w,1,bounced,.49)
            new=replacement.path(p,v,w,1,bounced,.49)
            assert old.shape==new.shape and old.tobytes()==new.tobytes()
        current.path=lambda *a,**kw: np.empty((0,10))
        assert study.attach(current) is current


def test_actual_runtime_candidate_stays_bit_exact_on_all_points():
    p=study._read(study.PROFILE);b=study._read(study.RESULT)
    assert b['complete'] and b['accepted']
    assert b['profile_sha256']==study._hash(study.PROFILE)
    assert b['protocol_sha256']==study._hash(study.PLAN)==p['protocol_sha256']
    assert [x['role'] for x in b['runs']]==list(study.ROLES)
    refs=p['profile']['rows']
    for r in refs:
        f=r['native_forecast_proof']
        assert f['calls']>0 and f['rows']>0 and f['python_sha256']==f['native_sha256']
    for run in b['runs']:
        assert run['exact_all']
        assert [r['workload'] for r in run['rows']]==list(study.EXPECTED)
        assert [r['exact'] for r in run['rows']]==[r['exact'] for r in refs]
        assert [r['answered'] for r in run['rows']]==[False,True,True,True]
