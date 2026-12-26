import numpy as np

from scripts.continual import packet_radius_practice as study
from scripts.continual.packet_radius_practice import archive,rule


def test_prefix_and_discarded_features():
    p = study.training(archive.read(archive.DATA/study.source.PANELS[486])['games'])
    for i in (0,23,46,69,93):
        assert len(p[f'n{i}'].errors)==i
    assert np.all(p['radius'].fit.cross==0)
    assert np.all(p['mean'].fit.cross[1:]==0)
    assert not np.allclose(p['rotated'].fit.cross,p['n93'].fit.cross)
    np.testing.assert_allclose(p['rotated'].fit.gram,p['n93'].fit.gram)


def test_only_select_from_two_verified_commands():
    d = archive.read(study.ROOT/'results.json')
    assert all(archive.digest(k)==v for k,v in d['pins'].items())
    earlier = archive.read(rule.ROOT/'results.json')
    cases = {(r['panel'],r['game'],r['leg']):r for r in earlier['rows']}
    for r in d['rows']:
        case = cases.pop((r['panel'],r['game'],r['leg']))
        for selected,chosen in zip(r['used'],np.transpose(r['wins']),strict=True):
            np.testing.assert_array_equal(chosen,np.array(case['wins'])[:,2 if selected else 0])
    assert not cases
    for group,transfer in [('development',False),('transfer',True)]:
        rows = [r for r in d['rows'] if (r['panel'] in study.EXTRA)==transfer]
        assert study.score(rows)==d['stats'][group]
        for name,source in (('n93','frozen'),('online','guard'),('cold','cold')):
            m = earlier['stats'][group]['roles'][source]
            assert d['stats'][group][name]['legal']==m['legal'][0]
            assert d['stats'][group][name]['stable']==m['stable']


def test_availability_explains_carry_over_reset():
    d = archive.read(study.ROOT/'results.json')
    cases = {(r['panel'],r['game'],r['leg']):r for r in d['rows']}
    carry,reset = [],[]
    for r in archive.read(rule.ROOT/'results.json')['rows']:
        case = cases[r['panel'],r['game'],r['leg']]
        if r['scores']['cold']['radius'] is not None:
            carry.append(case)
        # Every preceding request in these games provided one usable optical lesson.
        if r['leg']>=9:
            reset.append(case)
    assert len(carry)==70 and len(reset)==8
    ci,ri = study.MODES.index('cold'),study.MODES.index('reset')
    assert all(r in carry and r['used'][ci]==r['used'][ri] for r in reset)
    assert [r['id'] for r in reset if r['used'][ri]]==[9405]
