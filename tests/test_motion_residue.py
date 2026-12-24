import json
import numpy as np
from scripts.continual import motion_residue as model


def test_report_and_preserve_missed_activation():
    data=json.loads((model.ROOT/'results.json').read_text())
    assert model.report()==data
    for rows in data['records'].values():
        assert len(rows)==24
        assert [r['seed'] for r in rows if not r['n']]==[77711]
    for logs in data['logs'].values():
        assert len(logs)==8 and sum(x['nh'] for x in logs)==49
        assert len(logs[5]['turns'])==2


def test_no_use_of_current_or_later_commands():
    tape=model.study.sim.play.read(model.study.path('plain',0))[1]
    rows=model.motion_recall.public(tape)
    all_predictions,memory=model.replay(rows,'carry')
    assert len(memory['x'])==len(all_predictions)-2
    for k in [0,1,2,4,11,20]:
        j=all_predictions[k]['j']
        prefix=rows[:j]+[dict(rows[j],u=[1.,-1.,2.])]
        preds,saved=model.replay(prefix,'carry')
        assert len(saved['x'])==max(k-1,0)
        for name in model.METHODS:
            np.testing.assert_array_equal(preds[-1]['pred'][name],all_predictions[k]['pred'][name])
        np.testing.assert_array_equal(preds[-1]['hold'],all_predictions[k]['hold'])


def test_label_timing_and_stationary_turn():
    finite=[dict(q=[.1*i,.05,-.3*i],u=[.7]*3) for i in range(6)]
    trace,memory=model.replay(finite,'carry')
    assert len(trace)==5 and len(memory['x'])==3
    for j,label in enumerate(memory['y']):
        np.testing.assert_allclose(label,trace[j+1]['error']+trace[j+2]['error'])
    assert model.score(finite,trace,'linear')['nh']==3
