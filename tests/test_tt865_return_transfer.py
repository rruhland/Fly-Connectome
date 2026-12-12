from pathlib import Path
from statistics import median
from scripts.experimental import tt865_return_transfer as D, tt871_reply_sensitivity as R
from scripts.experimental.tt4_transfer_trial import _read,_hash


def test_transfer_order_and_credit():
    s,p = _read(D.ROOT/'summary.json'),_read(D.PLAN)
    assert s['advance'] and s['protocol']==_hash(D.PLAN)
    assert p['indices']==list(range(8,16)) and len(s['live'])==29
    scores,answers = [],[]
    for n,deck in enumerate(p['decks']):
        state = _read(D.LAST)['end']
        for i in p['indices']:
            f = D.path(n,i)
            assert _hash(f)==s['files'][f.name]
            z = _read(f)
            assert z['start']==state and z['protocol']==s['protocol']
            state = z['end']
            g = z['physical'] or _read(Path(p['groups'][n][i]))
            assert bool(z['physical'])==([n,i] in s['live'])
            scores.append(D.J.S.match.verify_stream(g,deck,i))
            assert g['complete'] and g['points'][-1]['reason']=='arm_fault'
            answers.append(sum(o['powered'] for pt in g['points'] for o in D.M.P.rally_outcomes(pt['events'])))
        assert median(scores[-8:])>median(s['old']['scores'][8*n:8*n+8])
    assert s['carry']==D.stats(scores,answers)
    assert median(scores)==31.5 and sum(answers)==1728 and scores.count(0)==1


def test_paired_partner_replies():
    s = _read(R.ROOT/'summary.json')
    assert s['protocol']==_hash(R.PLAN) and not s['cost']
    assert s['reached']==[[6,6],[4,2]]
    for n,i in enumerate(R.INDEX):
        for j in range(6):
            f = R.path(i,j)
            assert _hash(f)==s['files'][f.name]
            a,b = _read(f)['results']
            assert [a['paid'],b['paid']]==s['counts'][n][j]
            assert a['arrival']==b['arrival'] and a['target']==b['target'] and a['opening']!=b['opening']


def test_extended_streaks():
    from scripts.experimental import tt873_extended_games as X
    s = _read(X.ROOT/'summary.json')
    assert s['protocol']==_hash(X.PLAN) and not s['advance']
    state = _read(D.LAST)['end']
    deck = _read(X.PLAN)['deck']
    points = []
    for i,h in enumerate(s['files']):
        f = X.path(i)
        assert h==_hash(f)
        g = _read(f)
        assert g['start']==state and g['protocol']==s['protocol']
        assert g['complete'] and g['points'][-1]['reason']=='arm_fault'
        assert D.J.S.match.verify_stream(g,deck,i)==s['stats']['scores'][i]
        state = g['end']
        points.extend((i,pt,True) for pt in g['points'])
    c = X.P.summarize(points,X.P.coverage.calibration())
    assert c==s['coverage'] and c['legal']==43==c['answered']
    assert s['stats']['median']==1.5 and all(s['stats']['scores'])
