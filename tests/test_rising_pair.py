from pathlib import Path
import shutil
import subprocess
import pytest
from scripts.continual.rising_pair_score import change


def test_command_difference_is_distinct_from_motion():
    a = dict(trace=[dict(i=i, obs=0, measured=0, issued=0) for i in range(4)], contacts=[])
    b = dict(trace=[dict(i=i, obs=0, measured=int(i>=3), issued=int(i>=1)) for i in range(4)], contacts=[])
    assert change(a,b)==dict(write=1/30,motion=3/30)


@pytest.mark.skipif(not shutil.which('node'),reason='Node required for donor')
def test_rising_evidence_and_frozen_control():
    subprocess.run(['node','-e',"""
        const {forecast}=require('./scripts/continual/exposure_motor.cjs');
        const {ready}=require('./scripts/continual/delayed_contacts.cjs');
        const {rising,FirstEffect}=require('./scripts/continual/rising_pair.cjs');
        const {Response}=require('./scripts/continual/impact_receipt.cjs');
        const assert=require('node:assert/strict');
        const pts=[{t:.02,y:0,z:.06,vz:.5},{t:.06,y:0,z:.10,vz:1.}];
        assert.equal(forecast(pts),null);
        assert.equal(rising(pts.slice(0,1)),null);
        assert(rising(pts).time>.1);
        assert.equal(rising([{...pts[0],vz:-.5},pts[1]]),null);
        const a=new FirstEffect("online"),b=new Response("online");
        for(let i=0;i<=12;i++) {
          const fit=i%6?null:{time:(i+4)/30,velocity:[0,0,-2+i*.09]};
          const x=a.observe(i/30,ready,fit),y=b.observe(i/30,ready,fit);
          if(i<12) assert.equal(x,y);
        }
        assert.equal(a.count,2);
        assert.notEqual(a.slope(),b.slope());
    """],cwd=Path(__file__).resolve().parents[1],check=True)
