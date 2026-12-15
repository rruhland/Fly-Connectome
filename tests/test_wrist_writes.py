from scripts.continual import wrist_writes as job


def test_read_uses_only_earlier_selected_evidence():
    assert job.use('omit_other',True,1,0)
    assert not job.use('omit_same',True,1,0)
    assert not job.use('omit_adjusted',True,1,0)
    assert job.use('omit_adjusted',False,0,1)
    assert job.use('omit_fault',True,2,-1)
    assert not job.use('omit_win',False,2,-1)


def test_replay_writes():
    a = job.report()
    b = job._read(job.ROOT/'results.json')
    a.pop('cpu')
    b.pop('cpu')
    assert a==b
