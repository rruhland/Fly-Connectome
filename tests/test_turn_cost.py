from scripts.continual import turn_cost as study


def test_matched_reversal_counts_and_gaps():
    d = study.load(study.ROOT/'results.json',set())
    parts = study.grade(d['data'])
    assert parts==d['parts']
    for key in ('calibrated','fixed'):
        v = parts['matched_measured_3_3'][key]
        assert v['n']==40
        assert sum(v['gap'].values())==v['count']==sum(v['axis'].values())
        assert parts['matched_measured_3_2'][key]['count']==v['count']-v['gap']['3']


def test_ignore_small_velocity_before_counting_direction_changes():
    block = [dict(i=i,issued=[0,x,0,0,0]) for i,x in enumerate([0,1,.99,2,0,0,1])]
    assert study.events(block,'issued',3)==[dict(axis='shoulder',tick=6,gap=2,distance=2.)]
