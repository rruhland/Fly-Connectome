import json
import subprocess
import numpy as np
from scripts.continual import ball_law_score as trial


def test_new_session_and_unobserved_bounces():
    code = """
    const {prior}=require('./scripts/continual/ball_law.cjs');
    console.log(JSON.stringify(['mean','last','constant'].map(k=>
      [[],[.41],[.41,.67]].map(v=>prior(k,v)))));
    """
    out = json.loads(subprocess.check_output(['node','-e',code],text=True))
    np.testing.assert_allclose(out,[[.8,.41,.54],[.8,.41,.67],[.57,.57,.57]])


def test_opening_depends_only_on_completed_flights():
    rows = trial.sim.play.read(trial.run.path(0))
    for role in trial.ROLES:
        history = [r for r in rows if r['role']==role]
        forecasts = trial.validate(history)
        assert forecasts[-1]['forecast'] is None and forecasts[-1]['lesson'] is None
        if role!='constant':
            assert forecasts[0]['ratio']==.8
            assert forecasts[1]['ratio']==forecasts[0]['lesson']
            assert any(r.get('delta_ms',0)<-80 for r in forecasts)
        # Omitting a never-activated drop leaves subsequent memory unchanged.
        assert forecasts[5]['lesson'] is None
        assert forecasts[6]['ratio']==forecasts[5]['ratio']
