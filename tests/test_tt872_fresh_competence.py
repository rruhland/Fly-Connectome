from pathlib import Path
from statistics import median
from scripts.experimental import tt872_audit as A
from scripts.experimental.tt4_transfer_trial import _read,_hash

E = A.E


def test_preassignment_and_primary():
    p = E.check()
    cards = p['deck']['assessment']
    assert len(cards)==E.N==24 and len(p['deck']['continuation_ids'])==16
    assert len(set(p['deck']['fingerprints'].values()))==40
    assert all(c['exposure']==('lateral' if i%2 else 'compact') for i,c in enumerate(cards))
    for d in _read(E.D.PLAN)['decks']+_read(E.X.PLAN)['decks']:
        assert not set(d['fingerprints'].values()) & set(p['deck']['fingerprints'].values())
    s = _read(E.ROOT/'audit-carry.json')['result']
    state = _read(E.D.LAST)['end']
    assert state==p['start'] and state['n']==[148,4686]
    scores = []
    for i in range(E.N):
        z,g = E.load('carry',i)
        assert z is g and g['start']==state and g['complete'] and g['points'][-1]['reason']=='arm_fault'
        assert g['trace'][0]['digest']==A.digest_json(state)
        state = g['end']
        scores.append(E.S.match.verify_stream(g,p['deck'],i))
        assert sum(c['legal'] for c in g['trace'])==scores[-1]==len(g['trace'])-1
    assert state['n']==[172,5638] and len(state['lessons'])==187
    assert s['scores']==scores and median(scores)==21.5 and scores.count(0)==2
    assert sum(scores)==952 and sum(s['replies']['answers'])==949
    assert s['geometry']['all']['contact']==976
    assert s['workspace']['grid']['at_least_one_return']==27


def test_serve_resume():
    g = E.load('carry',21)[1]
    assert [(p['opening_count'],p['closing_count'],p['reason']) for p in g['points']]==[
        (0,8,'opponent_miss'),(8,8,'no_playable_feed'),(8,54,'arm_fault')]
    assert g['points'][2]['credit'][0]['legal'] and len(g['trace'])==55


def test_all_controls():
    s = _read(E.ROOT/'summary.json')
    assert s['auditor']==_hash(Path(A.__file__)) and s['protocol']==_hash(E.PLAN)
    assert not s['panel_pass'] and s['opponent_target'] and not s['acceleration']
    assert set(s['results'])==set(E.ROLES)
    for k,r in s['results'].items():
        a = _read(E.ROOT/f'audit-{k}.json')
        assert a['protocol']==s['protocol'] and a['auditor']==s['auditor']
        assert a['result']=={name:v for name,v in r.items() if name!='different_openings'}
        assert [_hash(E.path(k,i)) for i in range(E.N)]==r['files']
        assert r['counts']['faults']==len(r['scores'])==24
        assert r['total']==sum(r['scores']) and r['median']==median(r['scores'])
        assert r['total']-sum(r['replies']['answers'])==r['counts']['unanswered']
    a = s['results']
    assert a['locked']['scores']==a['carry']['scores']
    assert len(a['locked']['changes'])==1 and a['locked']['changes'][0]['legal']==[False,False]
    assert a['cold']['median']==20 and a['stock']['median']==3
    assert a['stock']['counts']['live']==a['carry']['counts']['live']==24
