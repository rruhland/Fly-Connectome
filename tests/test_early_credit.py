import json
from pathlib import Path

import numpy as np
import pytest

from scripts.continual import early_credit as fit, early_credit_play as job


@pytest.fixture(scope='module')
def records():
    return [job.read(fit.ROOT/name) for name in ('fit.json.gz','results.json.gz')]


def test_paired_objective_discounts_loss_and_excludes_late_impacts():
    y = np.zeros((4,4,7))
    y[:,1,:4] = [.1,.070,.04,.41]
    y[1,2,:4] = [.2,.065,.03,.65]
    y[2,1,0] = .05
    y[3,2,:4] = [.2,.065,.03,.8]
    np.testing.assert_allclose(fit.effects(y,.8),[0.,2.2,-2.,0.])


def test_input_uses_quantized_readings_only():
    frames = [dict(choice=dict(originalH=2.,ratio=.6),opening=dict(rise=1.1,ratio=.55),
                   obs=dict(samples=[dict(y=.02)]))]*3
    q = np.zeros((3,9))
    q[-1,6:] = fit.run.STEP*np.array([1,2,3])
    u = np.arange(12).reshape(4,3)
    origin = u[0]
    x = fit.inputs(frames,origin,u,q)
    q[:,:3] = 1.e6
    np.testing.assert_array_equal(fit.inputs(frames,origin,u,q),x)
    np.testing.assert_allclose(x[:5],[2.,.6,2.,1.2,.02])
    np.testing.assert_array_equal(x[17:20],[1.,2.,3.])


def test_delays_leave_final_gains_and_other_axes_intact():
    p = np.linspace(1.,2.,142)
    for lags in fit.NEW.values():
        a = fit.delayed(p,lags)
        np.testing.assert_array_equal(p[:31],a[:31])
        np.testing.assert_array_equal(p[58:],a[58:])
        np.testing.assert_array_equal(p[39:58:9],a[39:58:9])
        for j,d in enumerate(lags):
            i = 31+9*j
            assert a[i]==pytest.approx(max(0,1-d)*p[i])


def test_practice_excludes_screen_and_shares_optics(records):
    model,played = records
    assert len(model['records'])==38
    assert not {r['seed'] for r in model['records']} & {r['seed'] for r in played['rows']}
    for r in model['records']:
        x = np.array(r['x'])
        assert x.shape==(fit.VARIANTS,23) and x[0,1]<.75
        assert np.all(x[:,:fit.VISION]==x[0,:fit.VISION])
        assert not np.asarray(r['effects'])[:,0].any()
    for d in records:
        assert fit.src.pins(list(map(Path,d['pins'])))==d['pins']


def test_prequential_controls_first_choices_and_silent_events(records):
    model,played = records
    assert len(played['rows'])==432
    for row in played['rows']:
        items = row['table']
        for key in job.MODES:
            a = items[key]
            if row['start'] is None:
                assert a['action']==0 and a['inputs'] is None
            if a['inputs'] is not None:
                forest = model['forests']['full' if key in job.COMPARE else key]
                values = fit.predict(forest,a['inputs'])
                assert a['action']==int(values.argmax()) and a['estimate']==values.max()
            hits = 0
            for v,z,_,t in a['contacts'][1:]:
                if v<=.05 or z<.045 or t>=row['deadline']:
                    break
                hits+=1
            assert hits==a['hits']
        if row['offer']==0:
            assert items['full']['pitch']==items['reset']['pitch']==items['recent']['pitch']
            for k,v in row['probe']['choices'].items():
                assert row['probe']['scores'][np.argmax(v)]==items[k]['hits']
    for k,arms in [('new',fit.NEW),('previous',fit.job.SCREEN)]:
        rows = [r for r in played['rows'] if r['arm'] in arms]
        assert job.stats(rows)==played['stats'][k]


def test_swaps_retain_release_and_exchange_only_the_action(records):
    from scripts.continual import early_credit_swap as exchange
    rows = records[1]['rows']
    archive = json.loads((fit.ROOT/'swap.json').read_bytes())
    for name,arms in [('new',tuple(fit.NEW)),('previous',fit.job.SCREEN)]:
        for mode,report in archive['stats'][name].items():
            assert report==exchange.swap(rows,arms,mode)
            if mode in ('vision','pooled'):
                assert all(entry['changed']==0 for entry in report['totals'])
            assert (report['totals'][0]['hits']
                    ==records[1]['stats'][name]['immediate'][mode]['hits'])
    witness = [r for r in rows if r['seed']==155502 and r['panel']=='both']
    assert len(witness)==9
    for r in witness:
        s = r['probe']['scores']
        action = int(np.argmax(r['probe']['choices']['full']))
        assert s[action]==(1 if r['arm'] in fit.NEW else 2)
