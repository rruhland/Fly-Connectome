from types import SimpleNamespace

import numpy as np

from scripts.experimental import tt120_course_parity as bench
from scripts.experimental import tt120_native_continuation as tt
from scripts.experimental import tt120_overlap_profile as profile
from scripts.experimental.tt4_transfer_trial import _read


def test_nominal_confirmations_are_real_exact_cross_batch_overlap():
    screened = _read(profile.ROOT / "screen.json")["pooled"]
    checked = _read(profile.ROOT / "raw-parity.json")["rows"]
    assert sum(r["matched"] for r in checked) == screened["exact_follow_ons"] > 0
    assert all(r["candidate_rows_bit_exact"] >= r["matched"] for r in checked)
    assert all(r["pool_bytes"] < 150_000 for r in checked)
    assert screened["exact_terminal_copies"] < screened["exact_follow_ons"] < screened["long_trials"]


def test_guard_rejects_unreviewed_native_topology(monkeypatch):
    monkeypatch.setattr(tt.physics.mujoco, "__version__", tt.REVIEWED_MUJOCO)
    rollout = SimpleNamespace(side=1, micro=8, axes=range(6), model=SimpleNamespace(
        nplugin=0, opt=SimpleNamespace(integrator=tt.physics.mujoco.mjtIntegrator.mjINT_IMPLICITFAST)))
    assert tt.supported(rollout)
    rollout.model.nplugin = 1
    assert not tt.supported(rollout)
    rollout.model.nplugin = 0
    rollout.micro = 4
    assert not tt.supported(rollout)


def test_even_subpixel_initial_world_difference_misses_the_exact_key():
    m = tt.physics.mujoco.MjModel.from_xml_string('''
        <mujoco><worldbody><body><freejoint/><geom size=".02"/></body></worldbody></mujoco>
    ''')
    a = SimpleNamespace(data=tt.physics.mujoco.MjData(m), _received_bounce=False)
    r = SimpleNamespace(arena=a, model=m)
    original = tt.state_key(r, tt.mpc.AIM, .35)
    a.data.qvel[0] = np.nextafter(0., 1.)
    assert tt.state_key(r, tt.mpc.AIM, .35) != original
    a.data.qvel[0] = 0.
    assert tt.state_key(r, tt.mpc.AIM, .35) == original
    a._received_bounce = True
    assert tt.state_key(r, tt.mpc.AIM, .35) != original


def test_complete_training_pairs_preserve_pixels_actions_and_bank():
    run = _read(bench.OUT)
    assert run["complete"] and len(run["rows"]) == 2
    for r in run["rows"]:
        assert all(r["parity"].values())
        assert r["arms"]["resume"]["resume_hits"] > 0
        assert r["arms"]["ordinary"]["resume_hits"] == 0
