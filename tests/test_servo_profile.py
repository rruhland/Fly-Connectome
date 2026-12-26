import json
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

import numpy as np
import pytest

from scripts.continual import body_choice, real_reversals, servo_profile
from scripts.continual.grip_residual import Residual

EXAMPLES = Path('artifacts/cl1300_ready_feedback/example')


def recording(i):
    return servo_profile.native(json.loads((EXAMPLES/f'drop-{i}.json').read_bytes()))


def test_flight_residual_needs_all_three_signals():
    b = Residual()
    for row in [(None,0,0),(3,None,0),(4,2,None)]:
        b.learn(*row)
    assert b.count==0 and b.read()==0
    b.learn(6,1,1)
    assert b.count==1 and b.read()==2  # One zero prior


def test_encoder_reversal_excludes_requests_at_or_after_the_scored_read():
    q = np.array([[0,0,0],[3,0,0],[1,0,0]])*real_reversals.STEP
    def event(v):
        u = np.zeros_like(q)
        u[:,0] = np.asarray(v)*real_reversals.STEP
        e, = real_reversals.measure(0,[0.,33.,66.],u,q)['events']
        assert e['reversed']
        return e
    assert event([5,-1,0])['within']
    assert not event([5,10,-5])['nearby']


def test_saved_profile_reproduces_uninterrupted_learning():
    p = servo_profile.Profile()
    a,b = recording(0),recording(1)
    p.replay(a)
    saved = json.loads(json.dumps(p.save()))
    copy = servo_profile.Profile(saved)
    with pytest.raises(ValueError,match='already'):
        copy.replay(a)
    with pytest.raises(ValueError,match='intervals'):
        copy.replay(b[:1]+b[3:])
    assert copy.save()==saved
    np.testing.assert_array_equal(copy.replay(b),p.replay(b))
    assert copy.save()==p.save()


def test_profiles_are_protected_and_weights_only_use_completed_intervals():
    a,b = recording(0),recording(1)
    p = servo_profile.Profile()
    p.replay(a)
    original = p.save()
    bank = body_choice.Choice([original])
    np.testing.assert_array_equal(bank.weight(),[.5,.5])
    with pytest.raises(ValueError,match='Duplicate'):
        bank.replay(a)
    with pytest.raises(ValueError,match='cadence'):
        bank.replay(b[:1]+b[3:])
    _,u,q = b[0]
    bank.tick(u,q)
    np.testing.assert_array_equal(bank.weight(),[.5,.5])
    pending = bank.pending.copy()
    _,u1,q1 = b[1]
    bank.tick(u1,q1)
    expected = np.minimum(abs(pending-(q1-q))/body_choice.STEP,5.).mean(axis=1)
    np.testing.assert_allclose(bank.loss,expected)
    assert original==p.save()
    full = body_choice.Choice([original])
    prefix = body_choice.Choice([original])
    np.testing.assert_array_equal(full.replay(b)[:3],prefix.replay(b[:4]))
    assert original==p.save()


def test_extracted_package_is_standalone_and_refuses_to_overwrite(tmp_path):
    with ZipFile('artifacts/cl1315_body_choice/body-choice.zip') as z:
        z.extractall(tmp_path)
    folder = tmp_path/'body-choice'
    def run(module,*args):
        return subprocess.run([sys.executable,'-E','-m','motion.'+module,'later.csv',*args],
                              cwd=folder,capture_output=True,text=True)
    args = ('--profile','desk-early.json','--save','new.json')
    result = run('body_choice',*args)
    assert result.returncode==0 and '0.06976 degrees' in result.stdout,result.stderr
    saved = (folder/'new.json').read_bytes()
    assert len(json.loads(saved)['seen'])==8
    assert run('body_choice',*args).returncode!=0
    assert (folder/'new.json').read_bytes()==saved
    result = run('servo_profile','--resume','desk-early.json')
    assert result.returncode==0 and '0.06946 degrees' in result.stdout,result.stderr
