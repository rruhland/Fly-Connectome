"""CL1650. Recreate control paths from the archived optical inputs."""
import json

import numpy as np
import pytest

from scripts.continual import pan_transfer as model, pan_transfer_capture as capture
from scripts.continual import pan_transfer_score as score
from scripts.continual.pan_transfer_capture import ROOT, history, digest


@pytest.fixture(scope='module')
def result():
    return json.loads((ROOT/'results.json').read_bytes())


def test_early_cue_interrupts_without_anticipation():
    limits = np.array([[.086]*5,[-2.]*5,[2.]*5])
    long = model.prepare(.5,limits,57)
    assert not long[12:].any() and not long[:,1:].any()
    for lead in range(1,30):
        np.testing.assert_array_equal(model.prepare(.5,limits,lead),long[:lead])
    assert .49<sum(long[:11,0])*.086<.5
    with pytest.raises(ValueError):
        model.prepare(.5,limits,0)


def test_first_four_writes_ignore_later_observations():
    rng = np.random.default_rng(1650)
    bank = (rng.normal(size=(50,6)),rng.normal(0,.02,size=(50,11)))
    limits = np.array([[.086]*5,[-2.]*5,[2.]*5])
    f = np.array([0.,1.,.5,0.,-1.,0.])
    revision = dict(length=3,changed=True,weight=.5,gain=.5,delta=[.3,0.,.05,0.,0.,0.])
    args = (bank,f,np.zeros(5),np.array([.5,0.,0.,0.,0.]),limits)
    base = model.finish(*args,dict(revision,changed=False))
    updated = model.finish(*args,revision)
    np.testing.assert_array_equal(base[:4],updated[:4])
    assert not np.array_equal(base,updated) and abs(updated).max()<=.8


def test_all_other_first_replies(result):
    excluded = {(a,b) for a,b in capture.ASSIGN}
    roster = {(k,i) for k in capture.PANELS for i in range(24)}
    assert {(r['panel'],r['i']) for r in result['rows']}==roster-excluded
    assert len(result['rows'])==42 and result['grades']==378
    assert len([r for r in result['rows'] if r['lead']<12])==1
    assert not {13551,12062,11294,10669,10318,11882}&{r['id'] for r in result['rows']}


def test_reconstruct_public_actions_and_grades(result):
    trials = history.load(score.TRIALS)
    for d in (trials,result,json.loads((ROOT/'capture.json').read_bytes())):
        assert all(digest(k)==v for k,v in d['pins'].items())
    with np.load(ROOT/'cuts.npz') as data:
        rows = score.inspect(trials,data)
    computed = score.summarize(rows)
    assert computed=={k:result[k] for k in computed}
    assert computed['advance']==all(computed['checks'].values())
    for r in rows:
        for a in r['arms']:
            assert a['stable']==all(a['wins'])
            assert len(a['hits'])==len(a['wins'])==3


def test_win_displacement_and_failures(result):
    base,minus,plus = result['combined']
    assert [a['wins'][0] for a in (base,minus,plus)]==[40,32,34]
    assert [a['stable'] for a in (base,minus,plus)]==[37,30,31]
    assert [a['turns'] for a in (base,minus,plus)]==[48,163,169]
    assert not result['advance'] and not plus['saved'] and not minus['saved']
    lost = [r for r in result['rows'] if r['id'] in plus['lost']]
    assert len(lost)==6 and all(r['arms'][0]['stable'] for r in lost)
    assert [r['id'] for r in lost if r['arms'][2]['hits'][0]]==[9424]
    assert [r['id'] for r in result['rows'] if not r['arms'][0]['wins'][0]]==[12364,6285]
