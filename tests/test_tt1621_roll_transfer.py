from pathlib import Path
from scripts.experimental import tt1623_release_roll as W
from scripts.experimental.tt4_transfer_trial import _read, _hash

C, R, A = W.C, W.R, W.A


def test_development_and_paired_observations():
    dev = _read(A.ROOT/'summary.json')
    assert all(_hash(Path(f))==v for f,v in dev['pins'].items())
    for i,r in enumerate(dev['rows']):
        assert r['source']==_hash(A.ROOT/f'roll-{i}.json.gz')
    result = C.analyze()
    assert result==_read(R.ROOT/'summary.json') and result['passed']
    for g in result['groups'].values():
        assert g['rolled']['total_good']>=90
        assert g['rolled']['stereo_good']>g['original']['stereo_good']
        assert g['rolled']['clean']==g['original']['clean']==8


def test_causal_projection_and_release():
    result = W.analyze()
    assert result==_read(W.ROOT/'summary.json')
    for i,row in enumerate(result['rows']):
        z = _read(W.ROOT/f'{i}.json.gz')
        optics = z['optics']
        complete = R.positions(optics)
        for n in range(1,len(optics)):
            assert R.positions(optics[:n])[-1]==complete[n-1]
        assert row['cue'] is not None
        assert abs(sum(h['command'][4]*z['stride'] for h in z['history'])+R.ROLL)<1e-10
