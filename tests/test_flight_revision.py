from copy import deepcopy
import json
from pathlib import Path
import numpy as np
import pytest

from scripts.continual import flight_revision as view, release_runway as runway
from scripts.continual import repeat_loss, repeat_loss_score, rise_transfer

prior = view.prior
fit = prior.fit
EXAMPLE = Path('artifacts/cl1300_ready_feedback/example')


def test_forecast_and_revision_do_not_consume_future_images_or_current_action():
    tape,images = next(fit.arc.report.records(EXAMPLE))
    r = view.inputs(tape,images)
    assert r['at']<r['revision']['time']<r['apparent']
    for key in ['at','time']:
        end = r['at'] if key=='at' else r['revision']['time']
        reads = [(t,[99]*3 if abs(t-end)<1e-5 else u,q) for t,u,q in tape if t<=end+1e-5]
        obs = view.inputs(reads,[s for s in images if s[0].read<=end])
        assert obs['label'] is None
        assert obs['motion']==r['motion'] and obs['x']==r['x']
        if key=='at':
            assert obs['revision'] is None
        else:
            assert obs['revision']==r['revision']


def test_model_keeps_its_forecast_when_future_label_changes():
    bank = json.loads(prior.BANK.read_text())
    w = json.loads(view.MODEL.read_text())['w']
    row = view.inputs(*next(fit.arc.report.records(EXAMPLE)))
    same = list(view.stream([row,row],bank,w))
    changed = list(view.stream([dict(row,label=100.),row],bank,w))
    assert same[0]['forecast']==changed[0]['forecast']
    assert same[1]['forecast']['frozen']==changed[1]['forecast']['frozen']
    assert same[1]['forecast']['local']!=changed[1]['forecast']['local']
    no = list(view.stream([None,dict(row,label=None),row],bank,w))
    assert all(r['n']==0 for r in no)
    assert no[2]['forecast']==same[0]['forecast']


def test_distance_uses_other_episodes_and_memory_handles_unfamiliar_motion():
    h = dict(motion=[0.]*12)
    bank = prior.reference([[h,h],[dict(motion=[1.]*12)]])
    assert bank['scale']==pytest.approx(np.sqrt(12))
    model = prior.Local(dict(bank,w=[0.]*20))
    r = dict(h,x=[1.,*([0.]*19)],label=100.,at=10.)
    old = model.forecast(r)
    model.feedback(r)
    assert old['transfer']==1 and model.forecast(r)['forecast']['adapt']==45
    new = model.forecast(dict(r,motion=[100.]*12))
    assert new['transfer']<.001
    assert new['forecast']['local']==pytest.approx(prior.passive(r['x']),abs=.001)
    with pytest.raises(ValueError):
        prior.reference([[h],[h]])
    with pytest.raises(ValueError):
        model.feedback(dict(r,label=float('nan')))


def test_detection_is_causal_and_does_not_promote_a_missing_contact():
    r = dict(seed=1,level=.6,trace=[dict(started=True,i=1,effect=dict(n=0)),
               dict(started=True,i=9,effect=dict(n=2))],
             contacts=[dict(time=.1),dict(time=.2,rise=.045,speed=.051)])
    record = runway.measure(r)
    assert record['powered'] and not record['pair'] and record['margin'] is None
    c = deepcopy(r)
    c['contacts'].append(dict(time=.3,rise=.045,speed=.05))
    result = runway.summary([record,runway.measure(c)])
    assert result['contacts']==1 and result['pairs']==result['before']==0


def test_later_response_only_changes_after_shared_impact():
    assert repeat_loss_score.ratio(dict(speed_mm_s=100,departure=.65,approach=-1))==pytest.approx(.5)
    assert repeat_loss_score.ratio(dict(speed_mm_s=-100,departure=.65,approach=-.1)) is None
    with pytest.raises(ValueError):
        repeat_loss.source(np.nan)
    rows = json.loads(repeat_loss.BRANCHES.read_text())['rows']
    assert len(rows)==31
    changed = 0
    for r in rows:
        a,b = (r['result'][k]['actual']['hits'] for k in ('lower','higher'))
        assert a[0]==b[0]
        changed += a[1][1]!=b[1][1]
    assert changed>20


def test_rank_only_when_visible_and_different():
    first = [dict(seed=i,actual=25,lead=100,forecast=dict(test=30)) for i in range(4)]
    other = [dict(r,actual=15,forecast=dict(test=25)) for r in first]
    other[1]['lead'] = -1
    other[2]['actual'] = 20
    del other[3]['actual']
    result = rise_transfer.contrast(first,other)
    assert result['correct']['test']==[1,0,0]
    assert result['missing']==result['small']==result['no_contact']==1
