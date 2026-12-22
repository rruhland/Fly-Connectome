from threading import Event
from types import SimpleNamespace
import subprocess
import sys

import numpy as np
import pytest

from scripts.bouncing import checkpoint
from scripts.bouncing.live_rig import LiveRig
from scripts.bouncing.ready import Ready, Return
from scripts.bouncing.ready_views import save_fit, load_fit
from scripts.continual.bounce_compete import Competitive
from scripts.continual.bounce_rig import Rig
from scripts.continual.bounce_survey import Lens


def fresh(memory=None):
    motor = SimpleNamespace(n=0,recent=[],stride=np.full(5,.08),
                            gram=np.tile(np.eye(8)*.1,(8,1,1)),rhs=np.zeros((8,8)),
                            coefficient=lambda h:np.zeros(6))
    return Competitive(SimpleNamespace(model=motor),memory)


def test_inflight_commit_and_restart_excludes_pending_action(tmp_path):
    path = tmp_path/"motor.npz"
    learner = fresh()
    key = checkpoint.identity("arm",learner)
    ref = np.zeros(5)
    with checkpoint.Checkpoints(path,key) as writer:
        learner.observe(0,ref,ref)
        learner.acknowledge(ref+.01)
        writer.update(learner,0.)
        assert not path.exists()
        learner.observe(2,ref+.005,ref+.01)
        writer.update(learner,.04)
        writer.job.result()
        assert checkpoint.read(path,key).updates==5
        learner.acknowledge(ref+.02)
        learner.observe(4,ref+.015,ref+.02)
        writer.update(learner,.08)
        assert checkpoint.read(path,key).updates==5
        writer.update(learner,.08,final=True)
    with checkpoint.Checkpoints(path,key) as resumed:
        other = fresh(resumed.memory)
        assert other.model.n==15 and other.tick is None and other.expected is None
        for k,v in vars(learner.export()).items():
            np.testing.assert_array_equal(v,getattr(other.export(),k))
        other.observe(0,ref,ref)
        assert other.model.n==15
    with pytest.raises(ValueError,match="different alignment"):
        checkpoint.read(path,checkpoint.identity("another arm",fresh()))


def test_failed_write_preserves_last_complete_file(tmp_path,monkeypatch):
    path = tmp_path/"motor.npz"
    memory = fresh().export()
    checkpoint.write(path,"device",memory)
    invalid = fresh().export()
    invalid.gram[0,1,0] = np.nan
    with pytest.raises(ValueError,match="Damaged"):
        checkpoint.write(path,"device",invalid)
    assert np.isfinite(checkpoint.read(path,"device").gram).all()
    def fail(*args):
        raise OSError("Disk full")
    monkeypatch.setattr(checkpoint.os,"replace",fail)
    memory.updates = 2
    with pytest.raises(OSError,match="Disk full"):
        checkpoint.write(path,"device",memory)
    assert checkpoint.read(path,"device").updates==0
    assert list(tmp_path.iterdir())==[path]


def test_save_notice_excludes_failed_or_inflight_writes(tmp_path,monkeypatch):
    learner = fresh()
    path = tmp_path/"motor.npz"
    notices = []
    def report(count):
        assert checkpoint.read(path,"arm").updates==count
        notices.append(count)
    with checkpoint.Checkpoints(path,"arm",committed=report) as store:
        learner.model.n = 5
        store.update(learner,0.)
        assert store.memory is None and not notices
        learner.model.n = 10
        store.job.result()
        store.update(learner,.05)
        assert store.memory.updates==5 and notices==[5]
        def fail(*args):
            raise OSError("Disk full")
        monkeypatch.setattr(checkpoint.os,"replace",fail)
        with pytest.raises(OSError,match="Disk full"):
            store.update(learner,.1,final=True)
        assert store.memory.updates==5 and notices==[5]


def test_restart_after_interrupted_replacement(tmp_path):
    # Exit a disposable writer during the next save, before replacement.
    path = tmp_path/"motor.npz"
    learner = fresh()
    q = np.zeros(5)
    learner.observe(0,q,q)
    learner.acknowledge(q+.01)
    learner.observe(2,q+.005,q+.01)
    checkpoint.write(path,"arm",learner.export())
    child = """
import os,sys
from scripts.bouncing import checkpoint
store = checkpoint.Checkpoints(sys.argv[1],"arm")
store.memory.updates += 5
checkpoint.os.replace = lambda *_: os._exit(42)
checkpoint.write(store.path,store.key,store.memory)
"""
    assert subprocess.run([sys.executable,"-c",child,str(path)],timeout=30).returncode==42
    with checkpoint.Checkpoints(path,"arm") as store:
        resumed = fresh(store.memory)
        for key,value in vars(learner.export()).items():
            np.testing.assert_array_equal(value,getattr(resumed.export(),key))
        resumed.observe(0,q,q)
        resumed.acknowledge(q+.02)
        resumed.observe(2,q+.01,q+.02)
        store.update(resumed,.2,final=True)
    assert checkpoint.read(path,"arm").updates==10


def test_return_needs_actual_encoder_settling():
    back = Return(np.zeros(5))
    ref = np.deg2rad([8,-3,0,.01,1])
    for _ in range(12):
        delta = back.choose(ref,ref)*back.stride
        assert max(abs(delta))<=np.deg2rad(.8)
        ref = ref+delta
    np.testing.assert_allclose(ref,0.,atol=1.e-10)
    row = dict(ref=ref.tolist()+[.5],q=ref.tolist()+[.8])
    assert not any(back.arrived(row) for _ in range(4))
    assert not back.arrived(dict(row,q=[.05]*6))
    assert [back.arrived(row) for _ in range(5)]==[False]*4+[True]
    with pytest.raises(ValueError,match="local return"):
        back.choose(ref,np.ones(5))


def test_hold_and_stale_camera_never_begin_recovery():
    actions = []
    stop = Event()
    f = SimpleNamespace(pause=lambda:actions.append("hold"))
    cart = SimpleNamespace(profile=dict(verified=True,id="arm"))
    feed = SimpleNamespace(read=lambda:None)
    ready = Ready(None,f,cart,None,None,feed,stop,Event(),lambda *args:None)
    stop.set()
    ready.run(np.zeros(5),None)
    assert actions==["hold"]
    stop.clear()
    with pytest.raises(ValueError,match="both cameras"):
        ready.run(np.zeros(5),None)
    assert actions==["hold","hold"]


def test_reopen_fit_resets_all_encoders_and_checks_devices(tmp_path):
    lens = Lens(np.array([320.,240.]),np.eye(3),np.zeros(3),500.)
    views = LiveRig(None,0.)
    views.key = ("auto",False)
    views.fit = Rig(lens,lens)
    views.roll = 2.
    views.observe(.1,np.zeros(5))
    path = tmp_path/"survey.json"
    devices = [[1,0],[0,180]]
    save_fit(path,views,devices,"arm")
    copy = load_fit(path,None,devices,"arm")
    assert not copy.encoders and copy.roll==2.
    np.testing.assert_array_equal(copy.fit.fixed.rotation,np.eye(3))
    with pytest.raises(ValueError,match="changed"):
        load_fit(path,None,devices[::-1],"arm")
    with pytest.raises(ValueError,match="changed"):
        load_fit(path,None,devices,"other")
