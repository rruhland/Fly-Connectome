import json
import subprocess

import numpy as np
import pytest

from scripts.continual import clip_transfer,changed_travel
from scripts.continual.cross_axis import STEP


@pytest.mark.parametrize('order',['original','alternate'])
def test_change_and_recovery_without_new_requests(order):
    u = np.zeros((110+9*145,5))
    u[100:,1:4] = np.array([45,-29,-14])*STEP
    other = 'original' if order=='alternate' else 'alternate'
    def simulate(name,mode):
        output = subprocess.check_output(['node','scripts/continual/'+name+'.cjs',mode],
                                         input=json.dumps(u.tolist())+'\n',text=True)
        return np.array(json.loads(output)['quiet'])
    base = simulate('recall_plant',order)
    alt = simulate('recall_plant',other)
    actual = simulate('cycle_actuator',order)
    first,last = 110+3*145,110+6*145
    np.testing.assert_array_equal(actual[:first+1],base[:first+1])
    np.testing.assert_array_equal(actual[first+10:last+1],alt[first+10:last+1])
    np.testing.assert_array_equal(actual[last+10:],base[last+10:])
    assert np.any(actual!=base)
    for i in (first,last):
        change = np.diff(actual[i:i+11],axis=0)
        assert np.allclose(np.abs(change).sum(axis=0),abs(change.sum(axis=0)))
        assert np.max(abs(change))<=.15*np.max(abs(change.sum(axis=0)))+STEP


def test_no_commands_preserve_current_assignment():
    code = """const {choose}=require('./scripts/continual/arm_cycle.cjs');
const bank=Object.fromEntries(['reference','mean','021','102','wrong','201','210'].map(k=>[k,Array(24).fill(0)]));
const rows=Array(70).fill({q:[0,0,0],u:[1,2,3]});
console.log(JSON.stringify(choose('mean',rows,bank,{},false)));"""
    result = json.loads(subprocess.check_output(['node','-e',code],text=True))
    assert not result['active'] and result['best']=='mean'
    assert sum(result['probability'].values())==pytest.approx(1)


def test_motion_forecast_starts_with_current_command():
    u = np.zeros((13,3))
    u[3:6,0] = 2.
    x = changed_travel.taps(u)
    assert not x[:4].any()
    np.testing.assert_array_equal(x[4:7,0,:3],2*np.eye(3))
    assert x[7,0,0]==-2


def test_clip_is_used_before_receiving_a_lesson():
    ratio = clip_transfer.PRIOR
    def offer(j,value):
        return dict(seed=j,offer=j,contacts=[],trace=[
            dict(obs=dict(now=.1),opening=dict(time=.5+.4*ratio,ratio=ratio),
                 effect=dict(request=dict(time=.5,incoming=-2.),ratio=value))])
    def predict(value):
        return list(clip_transfer.evaluate([offer(0,value),offer(1,None)],10.,.74,.63))
    first,second = predict(.79)
    other,later = predict(.61)
    assert first['pred']==other['pred']
    assert first['pred']['both']==pytest.approx(296.)
    assert second['pred']['both']>later['pred']['both']
    assert second['pred']['clip']==later['pred']['clip']
