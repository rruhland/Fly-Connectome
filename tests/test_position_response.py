import json
import subprocess
import numpy as np

from scripts.continual import position_response as study,innovation_memory as errors


def test_response_predictions_are_made_before_the_read():
    arms = json.loads(study.corrected.STATE.read_text())
    initial = arms['broad']
    rng = np.random.default_rng(1071)
    play = [dict(q=q.tolist(),u=u.tolist()) for q,u in rng.normal(size=(40,2,3))]
    def session(rows):
        return [dict(prefix=rows[:10],play=rows[10:],origin=rows[9]['u'])]
    altered = play[:22]+[dict(play[22],q=[99.,99.,99.])]+play[23:]
    payload = dict(initial=initial,generic=study.body.prior(arms,'cold'),sessions=list(map(session,[play,altered])))
    a,b = json.loads(subprocess.check_output(['node',study.SCRIPT],input=json.dumps(payload),text=True))['results']
    assert a[0][:13]==b[0][:13] and a[0][13]['position']!=b[0][13]['position']
    for key in ('frozen','startup'):
        assert all(x[key]==y[key] for x,y in zip(a[0],b[0],strict=True))
    # Explicit solution of the position regression, through all previous reads.
    precision = np.linalg.inv(initial['P'])
    rhs = precision@initial['mean']
    u = np.zeros((9,3))
    for i,t in enumerate(play):
        if i>=10:
            x = (np.eye(3)[:,:,None]*np.diff(-u,axis=0).T[:,None,:]).reshape(3,24)
            np.testing.assert_allclose(a[0][i-10]['position'],x@np.linalg.solve(precision,rhs),atol=1.e-10)
        z = (np.eye(3)[:,:,None]*u[:8].T[:,None,:]).reshape(3,24)
        precision += z.T@z
        rhs += z.T@t['q']
        u = np.vstack([t['u'],u[:-1]])


def test_simulation_and_public_activations_are_separate():
    d = json.loads((study.ROOT/'results.json').read_text())
    assert [len(r) for r in d['rows']]==[8,8,10,7,8]
    assert study.summary([r['scores'] for r in d['rows'][4]])==d['groups']['real']
    for k in ('continuous','position'):
        assert min(d['contrasts'][k]['original']['diff'])>0.
        assert d['groups']['real'][k]['early']<d['groups']['real']['original']['early']


def test_residual_predicts_before_learning_and_handles_session_breaks():
    m = errors.Residual(1)
    m.update(np.ones(3))
    assert not m.read().any()
    m.update(-np.ones(3))
    assert (m.read()>0).all()
    m.history.fill(0.)
    assert not m.read().any()
    d = json.loads((errors.ROOT/'results.json').read_text())
    assert d['real']['n']['held']==216
    assert len(d['real']['reversals'])==6
    assert {r['axis'] for r in d['real']['reversals']}=={0}
