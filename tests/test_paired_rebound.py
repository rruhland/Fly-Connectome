import json
import subprocess
import numpy as np

from scripts.continual import paired_rebound as paired, relative_rebound as live


def test_historical_pairs_beat_each_individual_correction():
    result = json.loads((paired.ROOT/'results.json').read_text())
    assert result['passed'] and len(result['omitted'])==8
    for test in result['test']:
        assert len(test['rows'])==40 and paired.summarize(test['rows'])==test['overall']
        for field in ('launch','time'):
            assert paired.better(test['overall'],field)
            errors = test['overall'][field]['mae']
            assert errors['both']<errors['displaced']


def test_delivered_cue_is_sufficient_for_online_formula():
    row = paired.first.sim.play.read(paired.seen.path(0))[0]
    model = row['start_response']
    trial = paired.evaluate(row,model,model)
    trace = row['trace'][:trial['index']+1]
    prefix = paired.forecast(trace,model,model)
    assert prefix==trial['pred']
    e = trace[-1]['effect']
    z = np.asarray([t['encoder'] for t in trace])@paired.rate.LEVER*.001
    t1 = next(t['effect']['request']['time'] for t in reversed(trace) if not t['effect']['n'])
    args = [e['cue'],e['request'],t1,z.tolist(),live.condition('local',0,model),e['cue']['at'],e['slope']]
    code = """
    const {revise}=require('./scripts/continual/relative_rebound.cjs');
    const args=JSON.parse(require('node:fs').readFileSync(0,'utf8'));
    process.stdout.write(JSON.stringify(revise(...args)));
    """
    actual = json.loads(subprocess.check_output(['node','-e',code],input=json.dumps(args),text=True))
    assert 'adjusted' in actual
    predicted = prefix['both']
    np.testing.assert_allclose([actual['speed'],actual['rise'],actual['time']],
        [predicted['speed'],predicted['launch'],predicted['time']],atol=1.e-10)
    # Later ball motion must not affect the forecast.
    bad = dict(row,trace=trace+[None],contacts=[])
    assert paired.evaluate(bad,model,model)['pred']==prefix


def test_closed_loop_changed_only_after_the_first_forecast_and_cost_two_pairs():
    from scripts.continual import relative_rebound_score as score
    d = json.loads((live.ROOT/'results.json').read_text())
    rows = score.sim.play.read(live.path(1))
    for r in rows:
        assert score.revisions(r,1)==d['revisions'][1][r['role']][r['offer']]
    assert paired.summarize(d['forecasts'])==d['fixed']
    assert all(paired.better(d['fixed'],k) for k in ('time','launch'))
    assert d['differences']['prior']['pair']['losses']==[108013,108014]
    assert not d['passed']
    assert all(not v['held'] and not v['early'] for v in d['prep'].values())
