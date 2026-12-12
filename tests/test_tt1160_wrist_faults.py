"""Historical-only fault counterfactuals, guardrails and independent replay."""
from pathlib import Path
from scripts.experimental import tt1161_wrist_timing as D
from scripts.experimental.tt4_transfer_trial import _read,_hash

W = D.W


def test_all_native_faults_matched():
    p,s,d = _read(W.PLAN),_read(W.ROOT/'summary.json'),_read(D.REPORT)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    assert _hash(W.PLAN)==s['protocol'] and d['source']==_hash(W.ROOT/'summary.json')
    assert _hash(Path(D.__file__))==d['script']
    assert len(d['rows'])==len(s['files'])==8
    for i,h in enumerate(s['files']):
        assert _hash(W.path(i))==h
        case = _read(W.path(i))
        assert case['protocol']==s['protocol']
        assert D.assess(i,case)==d['rows'][i]
        for arm in W.ROLES:
            assert set(case['arms'][arm])==set(map(str,W.OFFSETS))
            for key,r in case['arms'][arm].items():
                assert r['same'] and r['arrival']==case['meta']['arrival']
                assert r['switch']==(case['meta']['early'] if key=='early' else case['meta']['cue']+int(key))
                assert max(abs(v) for u in r['tape'] for v in u)<=.8
                assert all(abs(u[5])<1.e-12 for u in r['tape'])
                assert r['legal']==('replay' in r)


def test_substitution_scores_and_clocks():
    s = _read(W.ROOT/'summary.json')
    d = _read(D.REPORT)
    for name in W.ROLES:
        for offset in W.OFFSETS:
            k = str(offset)
            assert s['stats'][name][k]['mismatch']==[]
            assert d['repaired'][name][k]==s['stats'][name][k]['repaired']
    assert all(row['crossing']['wrist']==0 for row in d['rows'])
    assert d['errors']['0']['wrist']['median'][0]>d['errors']['0']['fixed']['median'][0]


def test_slow_receipt_sensitivity():
    d = _read(D.REPORT)
    assert d['contact_after_hold']==[4]
    assert d['rows'][4]['id']==14294
    assert all(d['rows'][4]['roles'][v]['after_hold']==['5','10'] for v in W.ROLES)
    assert d['repaired']['fixed']==d['excluding_late']['fixed']
    assert [len(d['excluding_late']['grade'][str(k)]) for k in W.OFFSETS]==[2,3,3,1]
