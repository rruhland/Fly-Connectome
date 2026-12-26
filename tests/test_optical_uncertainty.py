import numpy as np

from scripts.continual import optical_uncertainty_score as score
from scripts.continual.optical_uncertainty_score import archive,rule,src,cal


def test_nine_lessons_and_the_current_label():
    model = rule.Model()
    sample = np.zeros(6),np.ones(14)
    label = cal.SCALE.copy()
    for _ in range(8):
        model.observe(sample,label)
    assert model.radius() is None
    model.observe(sample,label)
    assert model.radius()==1.  # Maximum of nine pre-update errors, the very first residual.
    reader = rule.Reader(model)
    before = reader.read(5*label,sample)
    assert before['guard']['selected'] and not before['cold']['selected']
    assert rule.routes(before)[4]=='raw' and rule.routes(before)[-1]=='online'
    assert not reader.read(label,sample)['guard']['selected']
    reader.observe(sample,-50*label)
    after = reader.read(5*label,sample)
    assert before['frozen']==after['frozen'] and before['guard']!=after['guard']
    assert model.fit.n==9 and reader.cold.fit.n==1


def test_transfer_matches_public_decisions():
    source = rule.ROOT/'transfer.json.gz'
    tape = archive.read(source)
    assert all(archive.digest(k)==v for k,v in tape['pins'].items())
    plans = src.schedules({930:archive.DATA/'cl930_pace_games/original/live-1.json.gz',
                          1102:archive.DATA/'cl1102_inward_play/original/live-0.json.gz'},set())
    assert len(plans[930])==19 and len(plans[1102])==6
    for r in tape['rows']:
        d = plans[r['panel']].pop((r['game'],r['leg']))
        assert all(r[k]==v for k,v in d.items())
        u,q = np.array(r['rates']),np.array(r['q'])
        assert np.all(u[:,:4]==u[:1,:4]) and np.all(q[:,:5]==q[:1,:5])
    assert not any(plans.values())


def test_no_overstatement_of_update_benefit():
    data = archive.read(rule.ROOT/'results.json')
    assert all(archive.digest(k)==v for k,v in data['pins'].items())
    for group,transfer in [('development',False),('transfer',True)]:
        rows = [r for r in data['rows'] if (r['panel'] in (930,1102))==transfer]
        assert score.summarize(rows)==data['stats'][group]
        for r in rows:
            assert r['routes']==rule.routes(r['scores'])
            for k,name in enumerate(r['routes']):
                index = rule.MODES.index(name)
                assert all(w[k]==w[index] for w in r['wins'])
    d = data['stats']['development']['roles']
    assert d['guard']['stable']==d['frozen']['stable']==32
    assert d['guard']['lost']==d['guard']['stable_lost']==0


def test_optical_labels_precede_the_next_approach():
    panels = {**src.source.PANELS,930:'cl930_pace_games/original/live-1.json.gz',
              1102:'cl1102_inward_play/original/live-0.json.gz'}
    starts = {}
    for panel,path in panels.items():
        games = archive.read(archive.DATA/path)['games']
        starts[panel] = {p['card']['id'] for g in games for p in g['points']}
        for g in games:
            requests = g['requests']
            for r,nxt in zip(requests,requests[1:]):
                assert cal.K<r['revision']['learned_at']<nxt['tick']-r['tick']
    earlier = set.union(*(starts[k] for k in src.source.PANELS))
    assert earlier.isdisjoint(starts[930]|starts[1102])
    assert starts[930].isdisjoint(starts[1102])
