"""CL1645. Offline checks for the pulse, native logs and protected sibling test."""
from copy import deepcopy
import json

import numpy as np
import pytest

from scripts.continual import award_pan as pan, award_pan_capture as capture
from scripts.continual import award_pan_score as score, award_pan_verify as verify
from scripts.continual.award_pan_capture import ROOT, digest, history


def test_shared_bounded_pulse():
    limits = np.array([[.086]*5,[-1.8]*5,[1.8]*5])
    a = pan.pulse(.5,limits)
    np.testing.assert_array_equal(a,-pan.pulse(-.5,limits))
    assert np.max(abs(a))<.8 and not a[:,1:].any()
    np.testing.assert_allclose(a,a[::-1],rtol=0.,atol=1.e-12)
    np.testing.assert_allclose((a*limits[0]).sum(0),[.5,0,0,0,0],atol=1.e-12)
    with pytest.raises(ValueError):
        pan.pulse(1.,limits)


def test_receipt_is_public_and_prefix_is_matched():
    records,_ = capture.archives()
    for a,b in zip(records[::2],records[1::2],strict=True):
        start,stop = pan.window(a)
        assert start==pan.window(b)[0]==history.scoring.stamps(a)['receipt']
        assert a['obs'][:start+1]==b['obs'][:start+1]
        assert a['actions'][:start]==b['actions'][:start]
        assert stop-start>=pan.WIDTH


def test_reconstruct_grades_and_paths():
    source = history.load(score.TRIALS)
    records,old = capture.archives()
    result = json.loads((ROOT/'results.json').read_bytes())
    for item in (source,result,json.loads((ROOT/'capture.json').read_bytes())):
        assert all(digest(k)==v for k,v in item['pins'].items())
    with np.load(ROOT/'cuts.npz') as data:
        branches = score.detail(source['rows'],records,old,data)
    report = score.summarize(branches)
    assert report=={k:result[k] for k in report}
    assert report['grades']==216
    assert not report['opportunity']['advance'] and report['opportunity']['union']==[]
    for r in report['scores']:
        assert not r['losses']
        assert r['rescues']==([[12062,6]] if r['offset']==.5 and r['ending']!='fitted' else [])
    for r in source['rows']:
        assert np.max(np.abs(r['rates']))<=.8
        assert r['rates'][0][:4]==r['rates'][1][:4]
        for t in r['tests']:
            assert t['hit']==[a[18]==1 for a in t['approach']]
            assert all(not win or hit for win,hit in zip(t['legal'],t['hit'],strict=True))


def test_joint_criterion_requires_both_continuations_and_distinct_offsets():
    rows = deepcopy(json.loads((ROOT/'results.json').read_bytes())['branches'])
    # Fake two stable rescues on the same sign. This cannot justify a learner.
    for i in (0,4):
        rows[i]['arms'][1]['fitted']['stable'] = True
    assert not score.headroom(rows)['advance']
    rows[4]['arms'][1]['fitted']['stable'] = False
    rows[4]['arms'][2]['fitted']['stable'] = True
    assert score.headroom(rows)['advance']
    for name in ('original','fitted'):
        rows[5]['arms'][2][name]['stable'] = False
    assert not score.headroom(rows)['advance']


def test_whole_point_confirmation():
    trials = history.load(score.TRIALS)['rows']
    audit = json.loads((ROOT/'verification.json').read_bytes())
    assert all(digest(k)==v for k,v in audit['pins'].items())
    assert len(audit['verified'])==8
    for (i,k),r in zip(verify.requests(trials),audit['verified'],strict=True):
        t = trials[i]
        assert (r['id'],r['offset'],r['pan'],r['choice'])==(t['id'],t['shift'],t['offset'],k)
        assert r['hit']==t['tests'][0]['hit'][k] and r['legal']==t['tests'][0]['legal'][k]
        assert r['checked']==t['cue']-t['start']+len(t['q'][k])
