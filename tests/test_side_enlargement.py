import gzip
import json

from scripts.continual import side_enlargement as s


def test_grip_is_applied_only_to_reference():
    d = json.loads(gzip.decompress((s.ROOT/'results.json.gz').read_bytes()))
    assert all(s.util.digest(k)==h for k,h in d['pins'].items())
    for mount,rows in d['observations'].items():
        assert s.summarize(rows)==d['stats'][mount]
        for profile in rows:
            for mode in s.MODES:
                a,b = profile[mode],profile[mode+'-grip']
                assert all((x['hash']==y['hash'])==(j>=5) for j,(x,y) in enumerate(zip(a,b,strict=True)))
                assert s.measure(b)['reference']<s.measure(a)['reference']


def test_color_improves_error_but_misses_large_sizes():
    d = json.loads(gzip.decompress((s.ROOT/'results.json.gz').read_bytes()))
    for rows in d['stats'].values():
        assert all(r['center']==39 and not r['ok'] and not r['large'] for r in rows.values())
        assert rows['color']['mae']<rows['original']['mae']
        assert rows['color-grip']['pre']>.12


def test_held_failure_is_visible():
    blank = dict(ball=None,ratio=None,early=None)
    m = s.measure([blank]*5+[dict(blank,early=True,ratio=1.5)])
    assert m['reference'] is None and not m['early']['detected']
    assert m['early']['mae'] is None


def test_cancelling_any_constant_reference_leaves_size_gap():
    import numpy as np
    d = json.loads(gzip.decompress((s.ROOT/'results.json.gz').read_bytes()))
    def pairs(batch):
        return [(x,group[5]) for group in batch for x in group[5:] if x['early'] and x['ratio']>1.45]
    real = [x['ratio']/start['ratio'] for x,start in pairs([z['original'] for z in d['observations']['fast']])]
    assert len(real)==12
    np.testing.assert_allclose(np.percentile(real,[0,50,100]),[1.593,1.664,1.743],atol=.0006)
    for rows in d['observations'].values():
        for m in rows[0]:
            test = [x['ball'][2]/start['ball'][2] for x,start in pairs([z[m] for z in rows])]
            assert len(test)==12 and max(test)<1.1815
