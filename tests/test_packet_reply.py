import numpy as np

from scripts.continual import packet_reply as study


def test_prior_and_identical_prefix():
    old = study.fresh._read(study.TAPE)['games']
    active = study.fresh._read(study.ROOT/'practice/live-0.json.gz')['games']
    report = study.fresh._read(study.ROOT/'results.json')
    assert all(study.digest(k)==v for k,v in report['pins'].items())
    priors = study.history(old)
    for i,(stream,b,summary) in enumerate(zip(study.STREAMS,active,report['contrast']['rows'],strict=True)):
        a = old[stream]
        gain,n = priors[i]
        assert report['priors'][i]==[n,gain.cross,gain.norm]
        assert b['requests'][0]['history']==n
        assert b['requests'][0]['revision']['gain']==gain.read()
        assert a['points'][0]['card']==b['points'][0]['card']
        assert b['points'][0]['card']['id']==study.IDS[i]
        leg = summary['leg']
        t = b['requests'][leg]['tick']+4
        assert b['requests'][leg]['revision']['check']['selected']
        assert summary['gains'][0]==summary['gains'][1]
        p,q = a['points'][0],b['points'][0]
        assert p['obs'][:t+1]==q['obs'][:t+1]
        assert p['actions'][:t]==q['actions'][:t] and p['actions'][t]!=q['actions'][t]


def test_first_awards_are_distinct_from_later_returns():
    report = study.fresh._read(study.ROOT/'results.json')
    rows = report['contrast']['rows']
    assert [r['won'] for r in rows]==[[False,True],[True,True],[False,True],[False,True]]
    for r in rows:
        first,rest = map(lambda x:int(np.diff(x)[0]),([int(w) for w in r['won']],r['later_returns']))
        assert first+rest==r['delta']
