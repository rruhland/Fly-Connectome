"""CL1641. Compare chronological evidence, frozen-history dropout and Desk proxies."""
import gzip
from hashlib import sha256
import json
from pathlib import Path

import pytest

from scripts.continual import velocity_return as v, velocity_return_score as score


def frame(t,hand,ball=True):
    return dict(gate=dict(stamp=t),ball=ball,face=True,wrist=dict(stamp=hand,ball=True))


def test_camera_age_and_batch_order():
    good = frame(.95,.96)
    assert v.classify(1,[good]) == 'pair'
    assert v.classify(1,[good,frame(.99,.933)]) == 'unpaired'
    assert v.classify(1,[frame(.94,.93)]) == 'unpaired'
    assert v.classify(1,[frame(.93,.94)]) == 'missing'
    assert v.classify(1,[good,frame(.97,.96,False)]) == 'missing'
    assert v.classify(1,[]) == 'empty'
    for x in [frame(1.01,.99),frame(.98,1.01)]:
        with pytest.raises(ValueError):
            v.classify(1,[x])
    assert not v.imminent(.12-1/30)
    assert v.imminent(.12)
    assert not v.imminent(.121)


def test_desk_no_delivery_and_censoring():
    reads = [dict(read_ms=t) for t in (0,33,66)]
    f = dict(read_ms=0,frame_ms=-16,retained='0',point='1',ball_radius_ratio='1',
             face='1',wrist='1')
    records = score.desk_reads(reads,[f,dict(f,read_ms=66,frame_ms=60)])
    stats = score.proxy({'sample':records})
    assert stats['all']['counts'] == {'empty':1,'censored':1}
    assert stats['previous_missing']['counts'] == {'censored':1}
    with pytest.raises(ValueError):
        score.desk_reads(reads,[dict(f,frame_ms=1)])


def source(g,seed):
    path = Path('artifacts')/f"{score.PANELS['free']}{g}.json.gz"
    return next(r for r in json.loads(gzip.decompress(path.read_bytes())) if r['seed']==seed)


def test_natural_gap_and_prefix():
    r = source(1,139111)
    rows = list(v.reads(r))
    assert [p['valid'] for p in rows[21:25]] == [True,False,False,True]
    assert rows[22]['frames'][0]['ball'] is None and rows[23]['kind'] == 'pair'
    event, = [e for e in v.audit(r)['events'] if e['index']==23]
    assert event['outcome'] == 'recovery'
    prefix = dict(r,trace=r['trace'][:24],detections=[f for c in rows[:24] for f in c['frames']])
    last = v.audit(prefix)['events'][-1]
    assert last == dict(event,outcome='censored',stop=None)


def test_one_missing_ball_makes_pair_fallible():
    r = source(0,139104)
    a,b,c,d = list(v.reads(r))[22:26]
    assert b['valid'] and c['valid'] and not d['frames']
    age,vision = v.interrupted(a,b,c)
    assert c['kind'] == 'pair' and c['peak'] == 8
    assert v.imminent(age) and vision.previous[0] == c['frames'][0]['gate']['stamp']
    assert age+1/30 > .12
    assert v.grade(v.event(c,age,True),d,vision)['outcome'] == 'empty'
    assert v.interrupted(dict(a,active=False),b,c) is None


def test_clock_origin():
    r = source(1,139111)
    original = v.audit(r)
    for t in r['trace']:
        t['obs']['now'] += 10
        for item in t['obs']['samples']:
            if item:
                item['t'] += 10
    for f in r['detections']:
        f['gate']['read'] += 10
        f['gate']['stamp'] += 10
        if f['wrist']:
            f['wrist']['stamp'] += 10
    moved = v.audit(r)
    for before,after in zip(original['events'],moved['events'],strict=True):
        assert before['age'] == pytest.approx(after['age'])
        assert before['now']+10 == pytest.approx(after['now'])
        assert dict(before,now=after['now'],age=after['age']) == after


def test_all_archived_simulations():
    data = json.loads(gzip.decompress((score.ROOT/'results.json.gz').read_bytes()))
    for p,digest in data['pins'].items():
        if ':' not in p:
            assert sha256(Path(p).read_bytes()).hexdigest() == digest
    for panel,prefix in score.PANELS.items():
        rows = []
        for g in range(4):
            path = Path('artifacts')/f'{prefix}{g}.json.gz'
            group = json.loads(gzip.decompress(path.read_bytes()))
            rows.extend(dict(panel=panel,group=g,**v.audit(r)) for r in group)
        assert rows == [r for r in data['rows'] if r['panel']==panel]
        assert score.summary(rows) == data['panels'][panel]
    assert score.summary(data['rows']) == data['panels']['all']
    assert score.proxy(data['desk']['records']) == data['desk']['proxy']
    for r in data['rows']:
        for e in r['events']:
            assert e['age']+1/30 > .120
            if not e['stress'] and e['kind'] == 'pair':
                assert e['outcome']=='recovery' and e['large']


def test_same_cl1640_predicate_without_rendering():
    import ast
    def predicate(path):
        tree = ast.parse(path.read_text())
        f, = [node for node in tree.body if isinstance(node,ast.FunctionDef)
              and node.name == 'paired']
        return ast.dump(f)
    assert predicate(Path(v.__file__)) == predicate(Path(v.__file__).with_name('paired_position.py'))
