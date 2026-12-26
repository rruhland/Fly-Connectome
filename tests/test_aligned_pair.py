import numpy as np

from scripts.continual import aligned_pair_score as score


def test_native_and_first_ordinary_coverage():
    result = score.archive.read(score.ROOT/'results.json')
    native = score.archive.read(score.ROOT/'trials.json.gz')
    for data in (result,native):
        assert all(score.archive.digest(k)==h for k,h in data['pins'].items())
    rows = [score.compact(r) for r in sorted(native['rows'],key=lambda r:(r['panel'],r['game'],r['leg']))]
    assert result['rows']==rows and result['stats']['all']==score.group(rows)
    groups = result['stats']['all']
    assert groups['first']['changed']==groups['first']['n']==70
    assert groups['ordinary']['stable']==[264,266]
    for r in native['rows']:
        assert not np.any(np.asarray(r['rates'])[:,46:])
        assert r['wins'][0][0]==r['wins'][0][1]
