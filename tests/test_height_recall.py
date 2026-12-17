from scripts.continual import height_recall_score as score


def test_reaggregate_mount_outcomes():
    report = score._read(score.ROOT/'results.json')
    assert all(score.digest(k)==v for k,v in report['pins'].items())
    groups = report['groups']
    for i,g in enumerate(groups):
        rows = []
        for slot in (2*i,2*i+1):
            d = score._read(score.ROOT/f'case-{slot}.json.gz')
            assert all(score.digest(k)==v for k,v in d['pins'].items())
            assert d['gap']>0
            for r in d['rows']:
                rows.append(dict(r,**dict(zip(score.ROLES,r['outcomes'],strict=True))))
        assert len({(r['id'],r['leg']) for r in rows})==(81,70)[i]
        assert score.summarize(rows)==g['all']
        assert score.summarize([r for r in rows if not r['leg']])==g['opening']
        assert score.summarize([r for r in rows if r['leg']])==g['later']
        for part in g.values():
            for val in part.values():
                for k in ('original','raw'):
                    pairs = val[k]
                    assert val['legal']-part[k]['legal']==len(pairs['saved'])-len(pairs['lost'])
    shared = {r['id'] for r in score._read(score.low.ROOT/'results.json')['rows'] if r['leg']==1}
    assert score.summarize([r for r in rows if r['leg']==1 and r['id'] in shared])==report['common']
    assert score.assess(groups,report['common'])==report['decision']==dict(play=[],adapt=[])
