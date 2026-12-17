from scripts.continual import shared_frames_score as audit,shared_frames as study


def test_first_opportunity_uses_point_local_clock():
    points = [dict(reason='no_playable_feed',obs=[None]*4,opening_count=0,closing_count=0,offers=0),
              dict(obs=[None]*8,offers=1)]
    game = dict(points=points,requests=[dict(tick=10)])
    view = audit.first_offer(game)
    assert view['points']==points[1:]
    assert view['requests'][0]['tick']==6
    assert game['requests'][0]['tick']==10


def test_fixed_setting_and_equal_phase():
    d = study.Delay('fixed')
    assert d.age==4
    assert all(delay%4==0 for delay in study.SCHEDULE)
    d.reset()
    assert d.age==4


def test_reuses_rgb():
    from types import SimpleNamespace
    from unittest.mock import patch
    image = object()
    def observer(rig,dt,dense,cam):
        camera = SimpleNamespace(count=dict(scheduled_stereo=1,shared=1),rows=[],regions=lambda:('crop',None))
        return SimpleNamespace(camera=camera)
    roi = SimpleNamespace(observer=observer)
    def one_frame(a,res,env,roi):
        eye = roi.observer(None,None,False,res[0]).camera
        assert eye.regions()==(None,'shared')
        eye.rows.append({})
        eye.last_cropped,eye.last_frame = False,image
        assert res[0].capture() is image
        assert eye.regions()==('crop',None)
        return dict(obs=[None])
    with patch.object(study,'original',one_frame):
        result = study.shared(None,(None,),None,roi)
    assert result['frames']['shared']==1
