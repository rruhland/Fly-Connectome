from scripts.experimental.tt1190_human_cadence import human_windows, simulation_windows


def events():
    return {"0": "left_forehand_loop neutral", "40": "bounce",
            "60": "right_forehand_push", "100": "bounce",
            "120": "left_backhand_block", "132": "net",
            "138": "bounce", "150": "right_backhand_push"}


def test_same_side_and_replies():
    assert list(human_windows(events())) == [
        dict(same_side_s=1.0, reply_s=.25, after_bounce_s=.1,
             reply_time_change_s=.25, hand_switch=True, technique_switch=True)
    ]
    extended = dict(events(), **{"180": "bounce", "210": "left_forehand_push"})
    second = list(human_windows(extended))[1]
    assert second["same_side_s"] == .75
    assert second["hand_switch"] and not second["technique_switch"]


def test_no_bridging():
    for event in ("left_winner", "left_forehand_serve", "empty_event", "bounce"):
        assert not list(human_windows({**events(), "105": event}))
    assert not list(human_windows({**events(), "120": "right_backhand_block"}))
    damaged = events()
    del damaged["138"]
    assert not list(human_windows(damaged))


def test_no_pairs_across_simulation_points():
    def delivery(t):
        return dict(far_contact=dict(time=t), near_bounce=dict(time=t + .25),
                    near_contact=dict(time=t + .5))

    points = [dict(placements=dict(delivered=[delivery(0), delivery(1)])),
              dict(placements=dict(delivered=[delivery(2)]))]
    assert list(simulation_windows(dict(complete=True, points=points))) == [
        dict(same_side_s=1., reply_s=.5, after_bounce_s=.25, reply_time_change_s=0.)
    ]
