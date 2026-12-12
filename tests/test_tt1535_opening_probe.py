from pathlib import Path
from scripts.experimental import tt1535_opening_probe as M, tt1536_opening_context as C
from scripts.experimental.tt4_transfer_trial import _hash, _read


def test_opening_receipts():
    p = _read(M.PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    s = _read(M.ROOT/'summary.json')
    z = _read(M.ROOT/'context.json')
    assert z['summary']==_hash(M.ROOT/'summary.json')
    assert z['runner']==_hash(Path(C.__file__))
    assert s['protocol']==z['plan']==_hash(M.PLAN)
    rows = []
    for i,h in enumerate(s['files']):
        f = M.ROOT/f'case-{i:02}.json'
        assert _hash(f)==h and _read(f)['protocol']==s['protocol']
        r = _read(f)['row']
        rows.append(r)
        pt = M.opening(_read(M.L.ROOT/f'prior-{i:02}.json.gz'))
        assert r['actual']==pt['card']['id']
        for o in r['outcomes'][:3]:
            assert o['first'] is None and o['paid']==pt['credit'][0]['legal']
            assert not o['clock']['use']
        for o in r['outcomes'][3:]:
            assert bool(o['branch'])==r['offered']
            if o['branch']:
                assert o['branch']['replay']['legal']==o['paid']
    assert M.stats(rows)==s['stats'] and s['stats']['legal']==[10,10,10,11,8]
    assert rows[1]['assigned']==11258 and rows[1]['actual']==5448
    assert [r['slot'] for r in rows if r['offered'] and r['ratio']>1]==[6]
    assert rows[6]['body']['net'] and rows[6]['outcomes'][3]['paid']


def test_neighbors():
    n = _read(M.ROOT/'neighbors.json')
    assert n['summary']==_hash(M.ROOT/'summary.json')
    assert all(_hash(Path(f))==h for f,h in n['pins'].items())
    for r in n['rows']:
        for k in ('tt905','tt994'):
            assert 0<=r[k]['wins']<=5 and len(r[k]['ids'])==5
            assert sorted(r[k]['distance'])==r[k]['distance']
