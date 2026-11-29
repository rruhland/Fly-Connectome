from types import SimpleNamespace

import numpy as np

from scripts.experimental.tt196_island_audit import near_columns
from scripts.experimental.tt196_rollout_cpu import CPP, KEYS, TIMERS, instrument


def test_timing_source_keeps_solver_and_profile_slots():
    source=CPP.read_text()
    profiled=instrument(source)
    assert len(KEYS)==21 and len(TIMERS)==15
    assert profiled.count("mj_step(model, d);")==source.count("mj_step(model, d);")==1
    assert profiled.count("mj_copyData(d, model, source);")==1
    assert "mjcb_time=before_timer" in profiled
    assert CPP.read_text()==source


def test_trace_projects_out_only_far_columns():
    m=SimpleNamespace(nq=8,nv=7,nu=3,njnt=2,jnt_qposadr=np.array([0,7]),jnt_dofadr=np.array([0,6]))
    keep,far=near_columns(m,[1],np.array([0,2]))
    assert far==[6] and keep['ctrl']==[0,2]
    assert keep['qpos']==list(range(3,10))
    assert keep['qvel']==list(range(11,17))
    assert keep['warmstart']==list(range(18,24))
    assert keep['blade_pose']==list(range(25,37))
