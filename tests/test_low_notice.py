from scripts.continual import low_notice as observation,notice_score as scoring


def test_no_lookahead():
    x = [0.,.9,1.,1.,-1.,1.]
    track = [(j,x) for j in range(10)]
    assert observation.samples(track,None)==[]
    assert observation.samples(track,2)==track[3:8]
    track[5] = (5,None)
    assert observation.samples(track,2)==track[3:5]
    del track[5]
    assert observation.samples(track,2)==track[3:5]
    track[3] = (3,[0.,0.,1.,1.,-1.,1.])
    assert observation.samples(track,2)==track[3:4]


def test_reconstructed_notice():
    data = observation.report()
    stored = observation._read(observation.ROOT/'notice.json')
    assert data['low']==stored['low'] and data['all']==stored['all']
    assert data['premature']==0 and data['all'][0]['n']==85
    assert scoring.report()==observation._read(observation.ROOT/'results.json')
