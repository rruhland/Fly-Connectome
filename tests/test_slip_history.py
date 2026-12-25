from scripts.continual import slip_history_score as study
from scripts.continual.flight_lessons_score import load


def test_rotation_and_revisit():
    seeds = set()
    for g in range(4):
        trials = list(study.run.offers(g))
        assert len(trials)==22
        for j,((key,level,angle,i),_,_,tilt) in enumerate(trials):
            assert i==j and (level is None)==(j>=20)
            assert abs(angle-tilt)<=.85
            seeds.add(key['seed'])
        assert trials[6][-1]==-trials[10][-1]==trials[14][-1]!=0
        assert trials[14][1][1]==trials[8][1][1]
        assert trials[17][1][1]==trials[1][1][1]
    assert seeds==set(range(99201,99289))


def test_forgetting_only_when_new_feedback_received():
    learner = study.run.memory('erase')
    learner.update(learner.read([],0),dict(adjusted=1),[0])
    edge = dict(side=1,wrist=None)
    learner.update(learner.read([edge],0),dict(adjusted=None),[0])
    assert all(learner.entries)
    learner.update(learner.read([edge,edge],0),dict(adjusted=3),[0])
    assert learner.entries[:2]==[None,None]
    assert learner.read([edge,edge,dict(side=None,wrist=None)],0)['method']=='fixed'


def test_regrade():
    d = load(study.ROOT/'results.json',set())
    assert all(d[k]==v for k,v in study.grade(d['groups'],d['waits'],d['holds']).items())
    assert d['sections']['later']['scores']['filter']['n']==24
    assert all(len(v)==8 for v in d['waits'].values())
