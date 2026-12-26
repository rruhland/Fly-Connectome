import json
import subprocess
import sys
from zipfile import ZipFile

import pytest

from scripts.continual import ready_history_score as validation
from scripts.continual.ready_history_score import check,updated


def delayed():
    row = validation.sim.play.read(validation.trial.path(0))[2]
    assert row['seed']==129603
    return check.convert(row),row['delay_ms']


def test_delayed_camera_uses_encoder_samples_before_activation():
    data,ms = delayed()
    assert check.core.Replay(delay_ms=ms).drop(data)['lesson']==pytest.approx(.8064,abs=.001)
    new = updated.Replay(delay_ms=ms).drop(data)
    assert new['lesson']==pytest.approx(.7204,abs=.001)
    assert new['learned_ms']==pytest.approx(200.)


def test_missing_lower_bracket_does_not_teach_from_the_next_crossing():
    data,ms = delayed()
    data['exchanges'] = [t for t in data['exchanges'] if t['sampled']>=data['active']]
    session = updated.Replay(delay_ms=ms)
    out = session.drop(data)
    assert out['lesson'] is None and 'history' in out['skipped']
    assert list(session.memory.values)==[.55]
    assert out['forecast_ms']>0


def test_standalone_replay(tmp_path):
    with ZipFile(validation.ROOT/'ready-history.zip') as archive:
        archive.extractall(tmp_path)
    base = tmp_path/'ready-history'
    out = subprocess.check_output([sys.executable,'-E','-S','ready_history.py','example','--json'],cwd=base)
    a,b = json.loads(out)['rows']
    assert a['prior']==.55 and b['prior']==pytest.approx(.567,abs=.001)
    assert [round(x['forecast_ms']) for x in [a,b]]==[266,299]
