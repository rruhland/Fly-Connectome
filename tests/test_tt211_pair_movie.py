from scripts.experimental import tt211_pair_movie as movie


def test_tapes_are_an_identical_state_prefix_before_four_reward_landmarks():
    docs,_,tick=movie.checked()
    assert tick==436
    assert [r["score"]["learner"] for _,r,_ in docs]==[6,11]
    left,right=[r for _,r,_ in docs]
    assert left["actions"][:tick]==right["actions"][:tick]
    assert left["actions"][tick]!=right["actions"][tick]


def test_movie_receipt_keeps_native_time_and_holds_the_terminal_panel():
    p=movie._read(movie.MOVIE.with_suffix(".json"))
    assert p["video_sha256"]==movie._hash(movie.MOVIE)
    assert p["training_points_executed"]==0
    assert (p["left"],p["right"],p["exact_shared_control_states"])==("frozen","active",436)
    assert p["encoded"]["streams"][0]["nb_frames"]=="590"
    assert abs(p["duration_s"]-590/30)<.002
    assert p["render_checkpoints"][0]["own"]==[0,0]
    assert p["render_checkpoints"][1]["frame"]==218
    assert p["render_checkpoints"][1]["own"]==[4,4]
    assert p["left_finished_frame"]["finished"]==[True,False]
    assert p["left_finished_frame"]["own"]==[6,6]
    assert p["render_checkpoints"][-1]["own"]==[6,11]
    assert p["render_checkpoints"][-1]["finished"]==[True,True]
    assert all(m["exact_events"] and m["exact_placements"] for m in p["verification"].values())
