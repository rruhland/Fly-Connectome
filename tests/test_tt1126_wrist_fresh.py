"""Sealed assignments, persistent motor and native replay of the fresh pilot."""
from pathlib import Path

from scripts.experimental import tt1126_wrist_fresh as N, tt1127_wrist_registry as audit
from scripts.experimental.tt4_transfer_trial import _read, _hash


def test_fresh_wrist_stop():
    assert not N.stop([0,0,0])
    assert N.stop([0,0,0,100])
    assert N.stop([1,1,2,100])
    assert not N.stop([1,1,3,100])
    assert not N.stop([2,2,2,2,0,0,0,0])


def test_fresh_wrist_enrollment():
    p = _read(N.PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    ledger = _read(N.ROOT/'sources.json.gz')
    extra = _read(audit.REPORT)
    assert extra['protocol']==_hash(N.PLAN) and extra['auditor']==_hash(Path(audit.__file__))
    assert extra['identical'] and len(ledger)==extra['supplied']
    assert not set(ledger).intersection(extra['internal'])
    assert len(ledger)+len(extra['internal'])==p['allocator_files']==extra['total']
    assert all(_hash(Path(f))==h for f,h in extra['internal'].items())
    ids = [c['id'] for c in p['deck']['assessment']]+p['deck']['continuation_ids']
    fp = set(p['deck']['fingerprints'].values())
    assert len(set(ids))==len(fp)==24
    assert [c['exposure'] for c in p['deck']['assessment']]==['compact','lateral']*4
    for plan in (N.T.PLAN,N.C.source.PLAN):
        assert ledger[str(plan)]==_hash(plan)
        assert not fp.intersection(_read(plan)['deck']['fingerprints'].values())


def test_wrist_fresh_replay():
    result = _read(N.ROOT/'summary.json')
    assert result['protocol']==_hash(N.PLAN)
    games = N.completed()
    scores = [g['returns'] for g in games]
    assert result['scores']==scores
    assert N.stop(scores)==result['stopped']
    assert len(games)==(4 if result['stopped'] else 8)
    assert result['total']==sum(scores)
    assert result['median']==N.median(scores)
    assert result['zeros']==scores.count(0)
    for i,(game,item) in enumerate(zip(games,result['verified'],strict=True)):
        path = N.ROOT/f'replay-wrist-{i:02}.json'
        replay = _read(path)
        assert item['replay']==_hash(path)
        assert replay['source']==_hash(N.path(i))==item['source']
        assert replay['script']==_hash(Path(N.witness.__file__))
        assert replay['protocol']==result['protocol']
        assert replay['returns']==sum(item['stretches'])==game['returns']
        for row,proof in zip(game['points'],replay['points'],strict=True):
            assert proof['controls']==len(row['actions'])
            assert proof['events']==N.digest_json(row['events'])
            assert proof['placements']==row['placements']
            assert proof['adjudication']['closing']==row['closing_count']


def test_fresh_return_contact_coverage():
    games = N.completed()
    assert [g['returns'] for g in games]==[3,11,2,1,20,2,4,9]
    endings = []
    for g in games:
        point, = g['points']
        waiting = False
        hits = 0
        for event in point['events']:
            if event['kind']=='legal_return' and event['side']==-1:
                assert not waiting
                waiting = True
            if event['kind']=='contact' and event['side']==1:
                assert waiting
                waiting = False
                hits += 1
        assert not waiting and hits==point['offers']==g['returns']+1
        endings.append(point['terminal']['reason'])
    assert endings==['fixture_contact','long_past_endline']+['own_half']*6
    fixture = [e for e in games[0]['points'][0]['events'] if e['kind']=='fixture_contact']
    assert fixture[0]['collider']=='tt29_camera_foot'
