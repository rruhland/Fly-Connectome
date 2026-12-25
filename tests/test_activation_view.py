from scripts.continual import activation_view as trial


def test_missing_at_gate_remains_unavailable():
    marks = [trial.lens.Mark(32*j,32*j,g,j) for j,g in enumerate((None,5,2,4,2,5))]
    a = trial.measure(marks)
    assert a['gap'] is None
    assert a['first_ms']==64 and a['approach']==2 and a['drift_r']==2
    assert 'gap' not in trial.measure(marks[1:])
    assert trial.measure([])=={}


def test_timing_and_direction_are_distinct():
    marks = [trial.lens.Mark(32*j-16,32*j,g,x) for j,(g,x) in
             enumerate(((10,2),(6,1),(2,0),(5,1),(2,3),(5,4)))]
    a = trial.measure(marks,True)
    assert a['first_ms']==48 and a['first_read']==64
    assert a['approach']==-2 and a['drift_r']==3
    assert a['interval_ms']==64 and a['rise_r']==3
