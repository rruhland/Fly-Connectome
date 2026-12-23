from pathlib import Path
import shutil
import subprocess
import pytest
from scripts.continual.exposure_score import active, evaluate, ROOT
from scripts.continual.exposure_play import read


def test_activity_and_height_both_required():
    assert not active(dict(speed=.05,rise=.1))
    assert not active(dict(speed=.09,rise=.044))
    assert active(dict(speed=.051,rise=.045))


def test_second_hit_survives_passive_opening():
    row=read(ROOT/'case-0.json.gz')[0]
    record=evaluate(row)
    assert record['active'][:3]==[False,True,True]
    assert abs(record['predictions_ms'][1])<30
    assert record['write']>=record['gate']


@pytest.mark.skipif(not shutil.which('node'),reason='Node required for donor')
def test_fit_follows_clock_and_cannot_receive_future_packets():
    subprocess.run(['node','-e',"""
        const {forecast,policy}=require('./scripts/continual/exposure_motor.cjs');
        const {ready}=require('./scripts/continual/delayed_contacts.cjs');
        const assert=require('node:assert/strict');
        const points=[0,.032,.080,.112].map(t=>({t,y:.01,z:.22-4.8*t*t,vz:-9.6*t}));
        const before=forecast(points),after=forecast(points.map(p=>({...p,t:p.t+.4})));
        assert(Math.abs(after.time-before.time-.4)<1e-9);
        const play=policy('clock');
        assert.throws(()=>play({samples:[points[1]],allowed:true},ready),/Observation time/);
    """],cwd=Path(__file__).resolve().parents[1],check=True)
