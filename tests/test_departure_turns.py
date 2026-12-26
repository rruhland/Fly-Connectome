from scripts.continual.departure_turns import alerts, turns


def test_threshold_and_distance():
    assert turns([0,.1,0])=={}
    assert turns([0,1,0,0,0,1])=={2:(False,False),5:(True,True)}
    assert turns([0,1,0,0,0,0,1])[6]==(True,False)


def test_alerts():
    def row(now, point):
        return dict(started=True,effect=None,obs=dict(now=now,frames=[[now,[]]],samples=[point]))
    trace = [row(0,dict(y=0,z=-1,vz=1)),row(.03,None),row(.06,dict(y=0,z=-1,vz=-1))]
    assert alerts(trace)==({1},dict(blank=1,below=2,either=1))
    trace = [trace[0],dict(started=True,obs=dict(now=.07,frames=[],samples=[]))]
    assert alerts(trace)==({1},dict(blank=1,either=1))

def test_lateral():
    def row(t,y):
        point = dict(y=y,z=.1,vz=1,t=t+.5)
        return dict(started=True, effect=dict(request=dict(time=.7)),
                    obs=dict(now=t,frames=[[t,[]]],samples=[point]))
    tr=[row(0,.01),row(.03,.03),row(.06,.08)]
    assert alerts(tr)==(set(),dict(forward=1,edge=2))
