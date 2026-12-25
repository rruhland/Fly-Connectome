from scripts.continual import motion_start_score as study


def test_paired_first_drop():
    d = study.load(study.ROOT/'results.json',set())
    assert all(d[k]==v for k,v in study.grade(d['groups'],d['waits'],d['holds']).items())
    for g in range(4):
        rows = study.sim.play.read(study.run.path(g))
        assert len(rows)==16
        for i in range(0,16,4):
            learn,level,static,opposite = rows[i:i+4]
            for key in ('warm','idle','x'):
                assert learn[key]==level[key]==static[key]
            assert learn['warm']!=opposite['warm']
            assert learn['estimate']==learn['cue']['predictions']['both']
            assert level['estimate']==0. and static['estimate']==learn['cue']['predictions']['static']
