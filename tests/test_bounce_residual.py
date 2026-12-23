"""Desk 11. No hardware, cameras or network."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.bouncing.influence import audit
from scripts.bouncing.plate_score import BODIES, CL694, HOME, build, run
from scripts.bouncing.practice import save
from scripts.bouncing.residual_score import divergence
from scripts.bouncing.sandbox_demo import SANDBOX
from scripts.continual.bounce_desk import advance_contact
from scripts.continual.bounce_follow import Follow, rising
from scripts.continual.bounce_residual import Residual


def test_follow_waits_for_an_observed_rise_and_preserves_the_tick_floor():
    samples = []
    seen = []
    player = SimpleNamespace(tick=8,update=seen.append)
    advance_contact(player,3)
    follow = Follow(player,samples,4)
    def sample(t,z):
        samples.append(dict(stamp=t,point=None if z is None else [0.,0.,z]))
        player.update((19,0,0))
    sample(.01,.20)
    sample(.05,.17)
    sample(.08,None)
    sample(.18,.25)
    sample(.21,.253)
    assert not follow.seen and {d for d,_,_ in seen}=={16}
    sample(.25,.27)
    assert follow.seen and seen[-1][0]==12
    sample(.29,.23)
    assert not rising(samples) and seen[-1][0]==12
    player.tick = 15
    sample(.32,.21)
    assert seen[-1][0]==15
    assert not Follow(SimpleNamespace(update=seen.append),[],4.).seen


def test_only_the_updated_term_uses_acknowledged_history():
    model = SimpleNamespace(gram=np.zeros((8,8,8)),stride=np.ones(5),
                            state=np.zeros((5,5)),command=lambda *a:np.full(5,7.))
    table = np.eye(6)[0]
    learner = SimpleNamespace(model=model,start=None,prior=np.tile(table,(4,1)),
                              weights=lambda:np.ones(4),original=lambda h:table.copy(),
                              coefficient=lambda h:table+np.eye(6)[5])
    player = SimpleNamespace(model=model,rest=np.zeros(5))
    Residual(player,learner,np.zeros(5))
    goal = np.full(5,2.5)
    speed = np.zeros(5)
    np.testing.assert_array_equal(model.command(goal,speed,2.5),np.full(5,7.))
    learner.start = np.zeros((5,5))
    learner.start[4] = 2.
    np.testing.assert_allclose(model.command(goal,speed,2.5),[1.5,1.2,1.2,1.2,1.5])
    # The odd horizon, with no measured update, stays on the original path.
    np.testing.assert_array_equal(model.command(goal,speed,3.),np.full(5,7.))
    np.testing.assert_array_equal(learner.prior,np.tile(table,(4,1)))


def test_command_difference_counts_the_first_nonzero_increment():
    a = dict(targets=[[100,0,0,0,0,0],[133,1,0,0,0,0],[167,2,0,0,0,0]])
    b = dict(targets=[[133,1,0,0,0,0],[167,1,0,0,0,0]])
    assert divergence(a,a) is None
    assert divergence(a,b)==divergence(b,a)==167


@pytest.mark.skipif(not (SANDBOX/"tests/bridge_fake.py").is_file(),reason="Requires Sandbox fixture")
@pytest.mark.parametrize("weight,profile",[(0.,None),(0.,"carry1"),(.2,"follow1")])
def test_verified_audit_compares_fixed_observations_and_rejects_a_corrupt_decision(tmp_path,weight,profile):
    model = CL694()
    arm = build(model,HOME,"reset")[0].motor.__self__.player.arm
    def configure(t):
        t.start_stroke()
        t.pitch_weight = weight
        if profile:
            t.follow_rise()
            assert (t.drop.learner.baseline is not None)==(profile=="follow1")
        t.use_follow_through()
    result,trial = run(model,arm,98632,BODIES["bright"],"pan",configure=configure)
    assert result["trigger"]
    path = save(trial,"Demo",demo=True,root=tmp_path)
    report = audit(model,path)
    assert report["starting_updates"]==0 and report["updates"]>0
    assert report["versus_start"]==report["versus_table"]
    assert report["versus_fresh"]["peak_deg"]==0.
    assert report["versus_start"]["active"]==sum(r["wrote"] for r in trial.session.log)
    original = json.loads(path.read_bytes())
    if profile:
        assert trial.follow.seen and original["follow"]==profile
        path.write_text(json.dumps(dict(original,follow="unknown")))
        with pytest.raises(ValueError,match="Invalid follow-up profile"):
            audit(model,path)
    else:
        assert "follow" not in original
    original["exchanges"][-1]["request"][1] += .02
    path.write_text(json.dumps(original))
    with pytest.raises(ValueError,match="Proposal mismatch"):
        audit(model,path)
