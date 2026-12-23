"""Offline release checks using only completed camera observations."""
import cv2
import numpy as np
import pytest

from scripts.continual.bounce_cadence import Boundary
from scripts.continual.bounce_coupling import Coupling, transport
from scripts.continual.bounce_scene import IDENTITY
from scripts.continual.bounce_smear import patch


def texture():
    raw = np.random.default_rng(173).integers(0,255,(89,73),dtype=np.uint8)
    return cv2.GaussianBlur(raw,(3,3),.6)


@pytest.mark.parametrize("shift",[8,16,32,40])
def test_shared_downward_motion_is_measured_in_ball_radii(shift):
    image = texture()
    shifted = np.roll(image,shift,axis=0)
    assert transport((image,0),(shifted,0),shift/16)==pytest.approx(shift/16)
    assert transport((image,0),(image,0),shift/16) is None
    assert transport((shifted,0),(image,0),shift/16) is None


def test_absent_featureless_clipped_or_small_displacement_gives_no_vote():
    flat = np.full((89,73),100,np.uint8)
    visible = (texture(),0)
    assert transport(None,visible,1.) is None
    assert transport(visible,None,1.) is None
    assert transport((flat,0),(flat,0),1.) is None
    assert transport(visible,(visible[0],50),1.) is None
    assert transport(visible,visible,.2) is None
    assert transport(visible,visible,np.nan) is None


def candidate(monkeypatch,method,shift=16):
    # Isolate the additional veto from the existing candidate decision.
    detector = Coupling([320.,360.,70.],[[.20,.21]],method)
    detector.radius = 16.
    detector.rest = (.15,320.,160.,16.,360.,(320.,115.,22.))
    detector.anchor = (.15,320.,160.)
    image = np.zeros((480,640),np.uint8)
    image[104:193,284:357] = texture()
    detector.grip = patch((.15,image,IDENTITY),320.,160.,16.)
    detector.frame = (.20,np.roll(image,shift,axis=0),IDENTITY)

    def release(self,t,mark,wrist,blade):
        self.released = True
        self.cue = "table"
        return .12

    monkeypatch.setattr(Boundary,"observe",release)
    height = detector.observe(.20,[320.,160.+shift,16.],[320.,130.,22.],[320.,360.])
    return detector,height


def test_large_coupled_step_revokes_cue_and_requires_another_pause(monkeypatch):
    detector,value = candidate(monkeypatch,"relative",32)
    assert value is None and not detector.released and detector.cue is None
    assert detector.rest is detector.anchor is detector.radius is None
    assert detector.challenges==[(.20,2.,2.)]
    assert detector.rejected==.20 and detector.blocked[-1]==.20


def test_confirmation_never_uses_a_repeated_wrist_image(monkeypatch):
    detector,value = candidate(monkeypatch,"confirm")
    assert value is None and detector.deferred is not None
    assert detector.observe(.25,[320.,210.,16.],[320.,160.,22.],[320.,360.]) is None
    assert detector.deferred is None and not detector.released


def test_rejected_measurement_cannot_cancel_an_active_stroke(monkeypatch):
    detector,_ = candidate(monkeypatch,"relative")
    detector.released = True
    n = len(detector.challenges)
    assert detector.observe(.25,None,None,None)==.12
    assert len(detector.challenges)==n


def test_post_hold_replays_only_matched_observations_and_saves_numbers():
    import json
    from scripts.bouncing.profile_comparison import ProfileComparison
    blade = [320.,360.,76.]
    references = [dict(blade=blade[:2],shape=np.diag([76.**2,24.**2]))]*3
    audit = ProfileComparison(blade,False,references=references)
    image = np.full((480,640,3),140,np.uint8)
    image[98:146,280:360] = texture()[:48,:1,None]
    gray = cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    for i in range(12):
        t = i/20
        mark = [320.,150.+(24. if i==11 else 0.),20.]
        audit.append((t,gray,IDENTITY),image,image,[t,t],blade[:2],(mark,mark),True)
    result = audit.finish(True)
    assert result["ready"]==.55
    assert result["direction"]["coupling"]==dict(method="contour1",candidate=.55,vetoes=[])
    assert not audit.locked and not audit.recent
    json.dumps(result,allow_nan=False)


def test_contour_check_can_see_a_faint_translating_edge():
    from scripts.continual.bounce_coupling import contours
    faint = (112+texture().astype(float)/11.).astype(np.uint8)
    shifted = np.roll(faint,12,axis=0)
    assert transport((faint,0),(shifted,0),.75) is None
    assert contours((faint,0),(shifted,0),.75)==pytest.approx(.75)


def test_post_hold_local_veto_does_not_rewrite_the_live_release():
    from scripts.bouncing.profile_comparison import ProfileComparison
    blade = [320.,360.,76.]
    refs = [dict(blade=blade[:2],shape=np.diag([76.**2,24.**2]))]*3
    audit = ProfileComparison(blade,False,references=refs)
    rng = np.random.default_rng(110)
    still = rng.integers(35,225,(480,640),dtype=np.uint8)
    finger = cv2.GaussianBlur(rng.integers(0,255,(26,16),dtype=np.uint8),(3,3),.8)
    for i in range(12):
        t = i/20
        shift = 31 if i==11 else 0
        mark = [320.,160.+shift,16.]
        gray = still.copy()
        y = 131+round(.75*shift)
        gray[y:y+26,290:306] = finger
        image = cv2.cvtColor(gray,cv2.COLOR_GRAY2BGR)
        audit.append((t,gray,IDENTITY),image,image,[t,t],blade[:2],(mark,mark),True)
    result = audit.finish(True)
    assert result["ready"]==result["direction"]["guarded"]==.55
    local = result["direction"]["coupling"]
    assert local["candidate"] is None
    veto, = local["vetoes"]
    assert veto["stamp"]==.55 and veto["ball"]==pytest.approx(31/16)
    assert veto["support"]==pytest.approx(23/16,abs=.07)
