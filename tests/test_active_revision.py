import numpy as np
from scripts.continual import active_revision as actor,active_revision_score as score


def test_current_and_earlier():
    v = np.arange(6)*.01
    x,y,z = np.eye(6)[:3]*actor.SCALE
    mem = actor.Regression()
    mem.write(v,v+x,v+y)
    np.testing.assert_allclose(mem.read(v,v+x)['learn'],v+.5*y)
    mem.write(v,v+x,v+z)
    a = mem.read(v,v+x)
    np.testing.assert_allclose(a['learn'],v+(y+z)/3)
    np.testing.assert_allclose(a['omit'],v+.5*y)
    np.testing.assert_allclose(a['last'],v+.5*z)
    np.testing.assert_allclose(a['reverse'],v-(y+z)/3)


def test_packet_strict_prefix():
    def sample(depth):
        return False,[.01,depth,1.2,.1,-3.,-.5],[0.]*5,[.1]*5
    seq = [sample(.1),sample(-.71),sample(-.73)]
    assert actor.packet(seq[:2]) is None
    assert actor.packet(seq)[0]==2
    for x,y in zip(actor.packet(seq),actor.packet(seq+[sample(-1.)])):
        np.testing.assert_array_equal(x,y)


def test_scores_and_prefixes():
    d = score._read(score.ROOT/'results.json')
    assert all(score.digest(k)==v for k,v in d['pins'].items())
    for i,g in enumerate(d['groups']):
        rows = [r for j in (2*i,2*i+1) for r in score._read(score.ROOT/f'case-{j}.json.gz')['rows']]
        rows.sort(key=lambda r:r['measurement']['n'])
        for r in rows:
            u = np.array(r['u'])
            n = r['measurement']['t']
            np.testing.assert_array_equal(u[:,:n],np.repeat(u[:1,:n],len(u),axis=0))
        assert score.stats([r for r in rows if r['leg']])==g['later']
        assert score.stats([r for r in rows if not r['leg']])==g['opening']
    assert score.assess(d['groups'],d['rescues'])==d['decision']
