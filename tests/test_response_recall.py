import json
import numpy as np
from scripts.continual import response_recall_score as score

run=score.run


def test_unannounced_restore_and_separate_cameras():
    assert [run.alternate(g) for g in range(6)]==[False,True,False,True,False,True]
    for stream in run.STREAMS:
        tasks=list(run.tasks(stream))
        assert len(tasks)==9 and sum(c[1] is None for g,c,p in tasks)==3
        assert len(set(t[0] for t in tasks))==3
        assert sorted(t[1][0]['seed'] for t in tasks)==list(range(85401+stream*9,85410+stream*9))
    clock=run.sim.play.read(run.ROOT/'calibration.json.gz')['predictions']
    assert all(abs(clock[i]['local']-clock[i]['carry'])<1.e-10 for i in (0,9))


def test_retained_belief_and_restart():
    for i in run.STREAMS:
        for j in range(2):
            histories={k:[] for k in run.roles(j)}
            for r in run.sim.play.read(run.path(i,j)):
                h=histories[r['role']]
                score.check_models(r,json.loads(json.dumps(h)))
                h.append(run.validate_packets(r))
                if len(h)==1:
                    assert all(t['mass']==[1] for t in r['trace'])
                for t in r['trace']:
                    assert min(t['mass'])>=0 and abs(sum(t['mass'])-1)<1.e-9
            assert all(len(h)==9 for h in histories.values())


def test_causal_response_channels():
    row=next(r for r in run.sim.play.read(run.path(0,1)) if r['role']=='recall')
    assert len(row['prefix']['prep'])==30
    saved=run.validate_packets(row)
    for t in row['trace']:
        t['obs']=None
        t['effect']=None
        t['readout']=None
    assert run.validate_packets(row)==saved
    assert set(saved)=={'gram','rhs'}


def test_verified_scores():
    d=json.loads((run.ROOT/'results.json').read_text())
    assert d['hashes']==score.inputs()
    assert all(len(v)==12 for v in d['groups'].values()) and all(len(v)==6 for v in d['waits'].values())
    assert all(v==d[k] for k,v in score.grade(d['groups'],d['waits'],d['holds']).items())
    assert all(len(v)==18 for v in d['routes'].values())
